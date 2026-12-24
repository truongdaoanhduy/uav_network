"""Zero-sync GPU per-episode lossless diagnostic accumulator for training JSONL."""
from __future__ import annotations

from typing import Any
import torch

SUM_KEYS: tuple[tuple[str, str], ...] = (
    ('reward_local_ds_cognition', 'sum_reward_local_ds_cognition'),
    ('reward_gcs_ds_discovery', 'sum_reward_gcs_ds_discovery'),
    ('reward_new_false_positive', 'sum_reward_new_false_positive'),
    ('reward_held_false_positive', 'sum_reward_held_false_positive'),
    ('reward_failure_and_safety', 'sum_reward_failure_and_safety'),
    ('reward_blocked_motion', 'sum_reward_blocked_motion'),
    ('reward_radio_airtime', 'sum_reward_radio_airtime'),
    ('reward_aoi', 'sum_reward_aoi'),
    ('obstacle_collision_events', 'sum_obstacle_collision_events'),
    ('uav_uav_collision_events', 'sum_uav_uav_collision_events'),
    ('oob_events', 'sum_oob_events'),
    ('env_energy_j', 'sum_env_energy_j'),
    ('env_radio_energy_j', 'sum_env_radio_energy_j'),
    ('env_avoidable_radio_j', 'sum_env_avoidable_radio_j'),
    ('net_retry_events', 'sum_net_retry_events'),
    ('net_drop_events', 'sum_net_drop_events'),
    ('net_gcs_arrivals_events', 'sum_net_gcs_arrivals_events'),
    ('net_gcs_hops_events', 'sum_net_gcs_hops_events'),
    ('net_ss_gcs_offered_events', 'sum_net_ss_gcs_offered_events'),
    ('net_ss_gcs_received_events', 'sum_net_ss_gcs_received_events'),
    ('net_ss_gcs_arrivals_events', 'sum_net_ss_gcs_arrivals_events'),
    ('net_ss_gcs_delay_us_events', 'sum_net_ss_gcs_delay_us_events'),
    ('net_ss_gcs_hops_events', 'sum_net_ss_gcs_hops_events'),
)

FINAL_KEYS: tuple[tuple[str, str], ...] = (
    ('gcs_false_positive_cells', 'final_gcs_false_positive_cells'),
    ('battery_empty_uavs', 'final_battery_empty_uavs'),
    ('local_gcs_target_gap', 'final_local_gcs_target_gap'),
    ('terminal_success', 'terminal_success'),
    ('terminal_horizon', 'terminal_horizon'),
    ('terminal_battery_empty', 'terminal_battery_empty'),
    ('terminal_unsafe', 'terminal_unsafe'),
    ('terminal_mac_overflow', 'terminal_mac_overflow'),
)

ALL_OUTPUT_KEYS: tuple[str, ...] = tuple(out for _, out in SUM_KEYS + FINAL_KEYS)
NUM_SUM = len(SUM_KEYS)
NUM_TOTAL = len(ALL_OUTPUT_KEYS)


class EpisodeDiagnosticsV425:
    """Tracks per-env episode reward/collision/energy/terminal sums on GPU."""

    def __init__(self, *, envs: int, log_interval: int, device: torch.device) -> None:
        self.envs = int(envs)
        self.log_interval = int(log_interval)
        self.device = device
        self.accum = torch.zeros((self.envs, NUM_SUM), device=device, dtype=torch.float64)
        self.stage = torch.zeros((self.log_interval, self.envs, NUM_TOTAL), device=device, dtype=torch.float64)
        self.has_data = torch.zeros(self.log_interval, device=device, dtype=torch.bool)

    @torch.no_grad()
    def observe(self, slot: int, terminal: torch.Tensor, step_values: dict[str, torch.Tensor] | None) -> None:
        if not step_values:
            self.stage[slot].zero_()
            self.has_data[slot] = False
            self.accum.masked_fill_(terminal[:, None], 0.0)
            return
        for idx, (src_key, _) in enumerate(SUM_KEYS):
            val = step_values.get(src_key)
            if val is not None:
                self.accum[:, idx].add_(val.detach().to(device=self.device, dtype=torch.float64))
        row = self.stage[slot]
        t_mask = terminal[:, None]
        row[:, :NUM_SUM].copy_(torch.where(t_mask, self.accum, 0.0))
        for offset, (src_key, _) in enumerate(FINAL_KEYS):
            val = step_values.get(src_key)
            col = NUM_SUM + offset
            if val is not None:
                row[:, col].copy_(torch.where(terminal, val.detach().to(device=self.device, dtype=torch.float64), 0.0))
            else:
                row[:, col].zero_()
        self.has_data[slot] = True
        self.accum.masked_fill_(t_mask, 0.0)

    def snapshot_cpu(self, filled: int) -> tuple[Any, Any]:
        return (
            self.stage[:filled].detach().cpu().numpy(),
            self.has_data[:filled].detach().cpu().numpy(),
        )

    @staticmethod
    def row_dict(values_row: Any) -> dict[str, float]:
        return {name: float(values_row[i]) for i, name in enumerate(ALL_OUTPUT_KEYS)}

    def state_dict(self) -> dict[str, Any]:
        return {
            'schema': 'V425_EPISODE_DIAGNOSTICS_2',
            'envs': self.envs,
            'log_interval': self.log_interval,
            'accum': self.accum.detach().cpu().clone(),
            'stage': self.stage.detach().cpu().clone(),
            'has_data': self.has_data.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (not isinstance(state, dict)
                or state.get('schema') != 'V425_EPISODE_DIAGNOSTICS_2'
                or state.get('envs') != self.envs
                or state.get('log_interval') != self.log_interval
                or 'accum' not in state or 'stage' not in state or 'has_data' not in state
                or tuple(state['accum'].shape) != tuple(self.accum.shape)
                or tuple(state['stage'].shape) != tuple(self.stage.shape)
                or tuple(state['has_data'].shape) != tuple(self.has_data.shape)):
            raise ValueError('Incompatible V425 episode diagnostics checkpoint state')
        self.accum.copy_(state['accum'].to(device=self.device, dtype=torch.float64))
        self.stage.copy_(state['stage'].to(device=self.device, dtype=torch.float64))
        self.has_data.copy_(state['has_data'].to(device=self.device, dtype=torch.bool))
