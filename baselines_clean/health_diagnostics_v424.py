"""Passive V424 safety exposure and explicitly labeled policy/BN probes."""
import torch
from baselines_clean.hidden_norm_v421 import batchnorm_inference


class HealthDiagnosticsV424:
    def __init__(self, device):
        # True counts over this logging window, measured before retirement/reset.
        self.counts = torch.zeros(3, dtype=torch.float32, device=device)

    @torch.no_grad()
    def observe(self, alive_before, values):
        self.counts[0].add_(alive_before.float().sum())
        self.counts[1].add_(values["oob_events"].sum())
        self.counts[2].add_(values["uav_uav_collision_events"].sum()
                            + values["obstacle_collision_events"].sum())

    @torch.no_grad()
    def snapshot(self, model, obs):
        alive = model.adapter.get_alive_mask(obs)
        denominator = alive.float().sum()
        projected = torch.zeros((), dtype=torch.float32, device=obs.device)
        radial_sat = torch.zeros((), dtype=torch.float32, device=obs.device)
        # This is a probe of the current actor on the latest rollout observations,
        # not an estimate of all executed actions during this logging window.
        from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
        if isinstance(model, CanonicalMATD3FP32) or getattr(model, "_is_deterministic_actor", False):
            with batchnorm_inference(model.actor):
                action, _, pre_act = model.actor(obs, return_preactivation=True)
            xy_norm = action[..., :2].norm(dim=-1)
            if model.adapter.project_xy:
                projected = ((xy_norm>1.) & alive).float().sum() / denominator.clamp_min(1.)
            radial_sat = ((pre_act[..., :2].abs()>3.0).any(dim=-1) & alive).float().sum() / denominator.clamp_min(1.)
        else:
            with batchnorm_inference(model.actor):
                mean, _, _ = model.actor(obs)
            xy_box = torch.tanh(mean[..., :2])
            if model.adapter.project_xy:
                projected = ((xy_box.norm(dim=-1) > 1.) & alive).float().sum() / denominator.clamp_min(1.)
            radial_sat = ((mean[..., :2].abs() > 3.0).any(dim=-1) & alive).float().sum() / denominator.clamp_min(1.)
        squared = torch.zeros_like(projected)
        elements = 0
        for name in ("actor", "critic"):
            source = getattr(model, name)
            target = getattr(model, "target_"+name, None)
            if target is None:
                continue
            buffers = dict(target.named_buffers())
            for key, value in source.named_buffers():
                if key.endswith(("running_mean", "running_var")):
                    squared.add_((value-buffers[key]).square().sum())
                    elements += value.numel()
        n, oob, collisions = self.counts.unbind()
        bn_drift = (squared/elements).sqrt() if elements > 0 else torch.zeros_like(projected)
        measured = torch.stack((n.clone(), (n>0).float(),
            100.*oob/n.clamp_min(1.), 100.*collisions/n.clamp_min(1.),
            denominator, projected, radial_sat, bn_drift)).cpu().tolist()
        self.counts.zero_()
        out = dict(zip(("alive_uav_steps", "health_exposure_valid",
            "oob_per_100_alive_steps", "collision_per_100_alive_steps",
            "policy_probe_alive_count", "policy_probe_xy_projection_rate",
            "policy_probe_radial_sat_rate", "bn_running_stats_rms_drift"), measured))
        if elements == 0:
            out.pop("bn_running_stats_rms_drift", None)
        return out
