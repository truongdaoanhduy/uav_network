"""Single-hypothesis MATD3 trials; production defaults remain unchanged.

--torchrl-safe-tanh reproduces TanhDelta's FP32 safe transform, not the whole
BenchMARL algorithm. --counterfactual uses the existing replay-teammate actor
objective. At most one structural change is permitted per run.
Extra Q comparisons use identical replay minibatches, deterministic route
argmax and no random draws. They measure a policy/replay Q gap, NOT true Q bias.
"""
from __future__ import annotations
import argparse
import inspect
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from baselines_clean import matd3_benchmarl_fp32 as learner_module
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32 as BaseMATD3
from audit.v397_followup.torchrl_safetanh_reference import safetanh_noeps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v396_matd3_followup'))
from audit.v396_matd3_followup import measure_matd3 as probe


def install_safe_tanh(actor):
    original_forward = actor.forward

    def forward(obs, *, return_pre_tanh=False):
        _, logits, z = original_forward(obs, return_pre_tanh=True)
        continuous = safetanh_noeps(z)
        return (continuous, logits, z) if return_pre_tanh else (continuous, logits)

    actor.forward = forward


class CausalMATD3Trial(BaseMATD3):
    use_safe_tanh = False
    use_counterfactual = False

    def __init__(self, *args, **kwargs):
        safe_tanh = bool(type(self).use_safe_tanh)
        counterfactual = bool(type(self).use_counterfactual)
        if counterfactual:
            kwargs['counterfactual_actor'] = True
        super().__init__(*args, **kwargs)
        # Keep this instance's architecture guard after the factory flags reset.
        self.use_safe_tanh = safe_tanh
        self.use_counterfactual = counterfactual
        if safe_tanh:
            install_safe_tanh(self.actor)
            install_safe_tanh(self.target_actor)

    def save(self, *args, **kwargs):
        if self.use_safe_tanh:
            raise RuntimeError('SafeTanh trial is not a production checkpoint architecture')
        return super().save(*args, **kwargs)

    def load(self, *args, **kwargs):
        if self.use_safe_tanh:
            raise RuntimeError('SafeTanh trial is not a production checkpoint architecture')
        return super().load(*args, **kwargs)


@torch.no_grad()
def critic_comparison(agent, batch):
    obs = batch['obs'].float()
    alive = agent.adapter.get_alive_mask(obs, batch.get('alive_mask'))
    active = alive.any(-1)
    if 'valid_mask' in batch:
        active = active & batch['valid_mask'].bool()
    cont, logits = agent.actor(obs)
    executed = agent.adapter.apply_continuous(cont, alive)
    if agent.disc_dim:
        valid = agent.adapter.get_valid_disc_mask(obs, alive, batch.get('valid_disc_mask'))
        indices = logits.masked_fill(~valid, -1e9).argmax(-1)
        pi_oh = F.one_hot(indices, agent.disc_dim).float()
        pi_oh, _ = agent.adapter.apply_discrete_dead_mask(pi_oh, indices, alive)
        replay_oh = F.one_hot(batch['act_disc'].long(), agent.disc_dim).float()
    else:
        pi_oh = replay_oh = None
    state = agent._build_state(obs, batch.get('privileged'))
    q_pi = agent.critic(torch.cat([state, agent._pack_joint_action(executed, pi_oh)], -1))
    q_replay = agent.critic(torch.cat([state, agent._pack_joint_action(batch['act_cont'], replay_oh)], -1))
    selected = lambda x: x[active]
    mean = lambda x: selected(x).mean().item() if active.any() else None
    return {
        'population': 'current replay minibatch; post-update networks; deterministic joint policy',
        'active_worlds': int(active.sum()),
        'q1_policy': mean(q_pi[0]), 'q2_policy': mean(q_pi[1]),
        'q1_replay': mean(q_replay[0]), 'q2_replay': mean(q_replay[1]),
        'q1_policy_minus_replay': mean(q_pi[0] - q_replay[0]),
        'twin_disagreement_policy': mean((q_pi[0] - q_pi[1]).abs()),
        'twin_disagreement_replay': mean((q_replay[0] - q_replay[1]).abs()),
        'continuous_policy_replay_mse': mean((executed - batch['act_cont']).square().mean((1, 2))),
        'true_overestimation_measured': False,
    }


@torch.no_grad()
def gradient_pressure(agent, batch, raw, continuous):
    """Check the actual actor backward chain, without inferring true Q accuracy."""
    if raw is None or raw.grad is None or continuous is None or continuous.grad is None:
        return None
    z = raw.detach()[..., :agent.cont_dim]
    g = raw.grad.detach()[..., :agent.cont_dim]
    if agent.share_actor:
        z = z.reshape(*batch['obs'].shape[:2], agent.cont_dim)
        g = g.reshape_as(z)
    else:
        z, g = z.transpose(0, 1), g.transpose(0, 1)
    alive = agent.adapter.get_alive_mask(batch['obs'], batch.get('alive_mask'))
    if 'valid_mask' in batch:
        alive = alive & batch['valid_mask'].bool().unsqueeze(-1)
    mask = alive.unsqueeze(-1) & agent._pre_tanh_learned_mask.bool().view(1, 1, -1)
    denominator = mask.sum().clamp_min(1)
    reg = 2 * agent.cfg.pre_tanh_l2_weight * z * mask / denominator
    q_component = g - reg
    dloss_da = continuous.grad.detach()
    jacobian = 1 - continuous.detach().square()
    predicted = dloss_da * jacobian
    selected = q_component[mask]
    nonzero = mask & (q_component.abs() > 1e-10)
    pressure = -q_component * z
    return {
        'population': 'last actual pre-optimizer actor minibatch; active learned axes',
        'active_values': int(mask.sum()),
        'q_gradient_nonzero_values_gt1e_minus_10': int(nonzero.sum()),
        'outward_q_gradient_pct_all_active': float(100 * (pressure[mask] > 0).float().mean()) if selected.numel() else None,
        'outward_q_gradient_pct_nonzero': float(100 * (pressure[nonzero] > 0).float().mean()) if nonzero.any() else None,
        'dloss_da_mean_abs': float(dloss_da[mask].abs().mean()) if selected.numel() else None,
        'dloss_dz_q_mean_abs': float(selected.abs().mean()) if selected.numel() else None,
        'dloss_dz_regularizer_mean_abs': float(reg[mask].abs().mean()) if selected.numel() else None,
        'chain_rule_max_abs_error': float((q_component - predicted)[mask].abs().max()) if selected.numel() else None,
        'tanh_derivative_mean': float(jacobian[mask].mean()) if selected.numel() else None,
        'per_channel_outward_q_gradient_pct': [float(100 * (pressure[..., k][mask[..., k]] > 0).float().mean())
            if mask[..., k].any() else None for k in range(agent.cont_dim)],
        'gradient_direction_is_true_action_value_proof': False,
    }


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out', type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--torchrl-safe-tanh', action='store_true')
    group.add_argument('--counterfactual', action='store_true')
    options, remaining = parser.parse_known_args()
    if options.out.exists():
        raise FileExistsError(options.out)
    original_argv = sys.argv[:]
    original_trace = probe.Trace
    original_class = probe.CanonicalMATD3FP32
    original_runner_class = learner_module.CanonicalMATD3FP32
    CausalMATD3Trial.use_safe_tanh = options.torchrl_safe_tanh
    CausalMATD3Trial.use_counterfactual = options.counterfactual

    class CausalTrace(original_trace):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.last_continuous = None
            self.continuous_handle = self.agent.actor.register_forward_hook(self.capture_continuous)

        def capture_continuous(self, module, inputs, output):
            continuous = output[0]
            if continuous.requires_grad:
                continuous.retain_grad()
                self.last_continuous = continuous

        def update(self, batch):
            self.last_continuous = None
            try:
                return super().update(batch)
            finally:
                self.last_continuous = None

        def add(self, batch, result=None):
            super().add(batch, result)
            self.rows[-1]['critic_comparison'] = critic_comparison(self.agent, batch)
            pressure = gradient_pressure(self.agent, batch, self.last_raw, self.last_continuous)
            if pressure is not None:
                self.rows[-1]['gradient_pressure'] = pressure
                print('GRADIENT_PRESSURE', json.dumps({'update': self.agent.update_steps, **pressure}), flush=True)
            print('CRITIC_COMPARISON', json.dumps({'update': self.agent.update_steps,
                **self.rows[-1]['critic_comparison']}), flush=True)

        def close(self):
            super().close()
            self.continuous_handle.remove()

    probe.CanonicalMATD3FP32 = CausalMATD3Trial
    learner_module.CanonicalMATD3FP32 = CausalMATD3Trial
    probe.Trace = CausalTrace
    sys.argv = [original_argv[0], '--out', str(options.out), *remaining]
    try:
        probe.main()
    finally:
        probe.CanonicalMATD3FP32 = original_class
        learner_module.CanonicalMATD3FP32 = original_runner_class
        probe.Trace = original_trace
        CausalMATD3Trial.use_safe_tanh = CausalMATD3Trial.use_counterfactual = False
        sys.argv = original_argv
    report = json.loads(options.out.read_text())
    report['schema'] = 'V397_MATD3_CAUSAL_TRIAL'
    report['base_matd3_sha256'] = probe.digest(inspect.getfile(BaseMATD3))
    report['causal_probe_sha256'] = probe.digest(__file__)
    report['safe_tanh_reference_sha256'] = probe.digest(Path(__file__).with_name('torchrl_safetanh_reference.py'))
    report['causal_overrides'] = {
        'torchrl_safe_tanh': options.torchrl_safe_tanh,
        'counterfactual_actor': options.counterfactual,
        'safe_tanh_source': 'pytorch/rl v0.10.1, _SafeTanhNoEps; utils.py blob a64d55276c3d11929421f245aa456f59243beaed',
        'whole_benchmarl_reproduction': False,
        'zero_sync_claim': False,
        'q_gap_is_overestimation_proof': False,
    }
    options.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('CAUSAL_PROBE_COMPLETED', options.out, flush=True)


if __name__ == '__main__':
    main()
