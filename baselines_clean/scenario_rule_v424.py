"""Explicit V424 scenario identity layered outside the V423 contact/MAC hooks."""
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import weakref
import warp as wp
from baselines_clean.boundary_kernels_v424 import (
    capture_boundary_attempt_v424,
    restore_full_battery_v424,
    apply_boundary_attempt_penalty_v424,
)


def _validate_nonneg_weight(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be finite non-negative numeric, not bool')
    f = float(value)
    if not (math.isfinite(f) and f >= 0.0):
        raise ValueError(f'{name} must be finite and >= 0.0')
    return f


class ScenarioRuleV424:
    def __init__(self, world, *, e_max_j=None, battery_drain_enabled=False,
                 continuous_aoi_penalty_w=0.0, lambda_b=0.0, w_aoi=0.0):
        if getattr(world, '_scenario_rule_v424', None) is not None:
            raise ValueError('V424 scenario already attached')
        if getattr(world, '_no_route_world_v422', None) is None:
            raise ValueError('V424 requires the V423 no-route/contact runtime')
        if world.buffers['episode_step'].numpy().any():
            raise ValueError('Attach V424 before the first rollout')
        if not isinstance(battery_drain_enabled, bool):
            raise ValueError('battery_drain_enabled must be bool')
        aoi_w = _validate_nonneg_weight('continuous_aoi_penalty_w', continuous_aoi_penalty_w)
        air_w = _validate_nonneg_weight('lambda_b', lambda_b)
        confirm_aoi_w = _validate_nonneg_weight('w_aoi', w_aoi)
        self.world = weakref.proxy(world)
        self.closed = False
        self.battery_drain_enabled = battery_drain_enabled
        self.original_params = world.params
        updates = dict(
            zhang_padding_margin_m=0., zhang_max_fusion_v364=True,
            continuous_aoi_penalty_w=aoi_w, lambda_b=air_w, w_aoi=confirm_aoi_w,
        )
        if e_max_j is not None:
            if isinstance(e_max_j, bool):
                raise ValueError('e_max_j must be numeric, not bool')
            updates['e_max_j'] = float(e_max_j)
        params = replace(world.params, **updates)
        params.validate()
        self.original = {key: getattr(world, key) for key in (
            '_launch', 'export_state_dict', 'validate_state_dict', 'load_state_dict')}
        self.wrapped = dict(_launch=self.launch, export_state_dict=self.export,
                            validate_state_dict=self.validate, load_state_dict=self.load)
        folder = Path(__file__).parent
        self.contract = dict(version='V424_HARD_BOUNDARY_ZHANG_MAX_1', boundary_mode='hard',
            ds_fusion_mode='zhang_max',
            battery_drain_enabled=self.battery_drain_enabled,
            continuous_aoi_penalty_w=aoi_w,
            lambda_b=air_w,
            w_aoi=confirm_aoi_w,
            boundary_penalty='pre_clamp_attempt_once_per_alive_uav',
            rule_sha256=hashlib.sha256((folder/'scenario_rule_v424.py').read_bytes()).hexdigest(),
            kernel_sha256=hashlib.sha256((folder/'boundary_kernels_v424.py').read_bytes()).hexdigest())
        self.attempts = wp.zeros((world.envs, 6), dtype=wp.uint8, device=world.device)
        world.params = params
        world.buffers['v424_boundary_attempts'] = self.attempts
        for key, value in self.wrapped.items():
            setattr(world, key, value)
        world._scenario_rule_v424 = self

    def launch(self, kernel, dim, args):
        world = self.world
        b = world.buffers
        call = self.original['_launch']
        if kernel.key in ('_move_nominal_force_v400', '_move_nominal_force_accel_v400'):
            call(capture_boundary_attempt_v424, (world.envs, 6), [
                b['positions'], b['candidates'], b['battery'], b['step_blocked'],
                b['failed'], self.attempts, float(world.params.dt_s)])
        result = call(kernel, dim, args)
        if (not self.battery_drain_enabled
                and kernel.key in ('_move_nominal_force_v400', '_move_nominal_force_accel_v400')):
            call(restore_full_battery_v424, (world.envs, 6), [
                b['battery'], b['battery_comp'], world.network.state.radio_alive,
                b['step_blocked'], float(world.params.e_max_j)])
        if kernel.key == '_zhang_penalty_v284':
            call(apply_boundary_attempt_penalty_v424, world.envs, [
                self.attempts, args[10], b['reward'], b['reward_components'],
                b['safety_reason'], b['zhang_violations'], args[12]])
        return result

    def export(self):
        state = self.original['export_state_dict']()
        state['v424_scenario_contract'] = dict(self.contract)
        return state

    def validate(self, state):
        if state.get('v424_scenario_contract') != self.contract:
            raise ValueError('V424 scenario contract mismatch')
        return self.original['validate_state_dict'](state)

    def load(self, state):
        self.validate(state)
        return self.original['load_state_dict'](state)

    def close(self):
        if self.closed:
            return
        if any(getattr(self.world, k) is not v for k, v in self.wrapped.items()):
            raise RuntimeError('Restore outer hooks before V424 close')
        for key, value in self.original.items():
            setattr(self.world, key, value)
        self.world.params = self.original_params
        del self.world.buffers['v424_boundary_attempts']
        del self.world._scenario_rule_v424
        self.original.clear()
        self.wrapped.clear()
        self.closed = True
