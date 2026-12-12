"""Sequential CPU/CUDA MATD3 probes with explicit controlled ablations.

Offline runs reuse an explicitly supplied NPZ. Online runs call the production
Neighbor82 runner. Neither short run establishes convergence or optimal lambda.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import time
import numpy as np
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean import unified_e2e_train_eval_2xt4 as runner


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def actor_stats(agent, obs, valid=None):
    features = {}
    def capture_features(module, inputs):
        norms = inputs[0].norm(dim=-1)
        features.update(mean=norms.mean().item(), maximum=norms.max().item())
    handle = agent.actor.mlp.net[-1].register_forward_pre_hook(capture_features)
    try:
        action, _, z = agent.actor(obs, return_pre_tanh=True)
    finally:
        handle.remove()
    alive = agent.adapter.get_alive_mask(obs)
    if valid is not None:
        alive = alive & valid.bool().unsqueeze(-1)
    mask = alive.unsqueeze(-1) & agent._pre_tanh_learned_mask.bool().view(1, 1, -1)
    selected = z[mask]
    executed = agent.adapter.apply_continuous(action, alive)
    derivative = 1 - action.square()
    return {
        "sample_count": int(obs.shape[0]), "active_learned_values": int(mask.sum().item()),
        "penultimate_feature_norm": features,
        "final_weight_norm": agent.actor.mlp.net[-1].weight.norm().item(),
        "abs_z_max": z.abs().max().item(),
        "abs_z_mean": z.abs().mean().item(),
        "tanh099_pct_all": (100 * (action.abs() > .99).float().mean()).item(),
        "tanh099_pct_active": (100 * (selected.tanh().abs() > .99).float().mean()).item() if selected.numel() else None,
        "derivative_mean_active": derivative[mask].mean().item() if selected.numel() else None,
        "derivative_under001_pct_active": (100 * (derivative[mask] < .01).float().mean()).item() if selected.numel() else None,
        "per_channel_tanh099_pct": (100 * (action.abs() > .99).float().mean((0, 1))).tolist(),
        "per_channel_abs_z_mean": z.abs().mean((0, 1)).tolist(),
        "per_channel_derivative_mean": derivative.mean((0, 1)).tolist(),
        "per_channel_executed_mean": executed.mean((0, 1)).tolist(),
        "executed_xy_norm_mean": executed[..., :2].norm(dim=-1).mean().item(),
        "finite": bool(torch.isfinite(z).all()),
    }


class Trace:
    def __init__(self, agent, every, fixed_obs=None, fixed_valid=None):
        self.agent, self.every = agent, every
        self.fixed_obs, self.fixed_valid = fixed_obs, fixed_valid
        self.rows, self.last_raw = [], None
        self.last_batch, self.last_result = None, None
        self.handle = agent.actor.mlp.register_forward_hook(self.capture)
        self.original_update = agent.update
        agent.update = self.update

    def capture(self, module, inputs, output):
        if output.requires_grad:
            output.retain_grad()
            self.last_raw = output

    def add(self, batch, result=None):
        agent = self.agent
        obs = batch["obs"] if self.fixed_obs is None else self.fixed_obs
        valid = batch.get("valid_mask") if self.fixed_obs is None else self.fixed_valid
        row = {"update": agent.update_steps, **actor_stats(agent, obs, valid)}
        if result is not None:
            row["losses"] = {k: float(v.detach().item()) for k, v in result.items()}
            assert all(np.isfinite(v) for v in row["losses"].values()), row
        raw = self.last_raw
        if raw is not None and raw.grad is not None:
            z = raw[..., :agent.cont_dim].detach()
            g = raw.grad[..., :agent.cont_dim].detach()
            if agent.share_actor:
                z = z.reshape(*batch["obs"].shape[:2], agent.cont_dim)
                g = g.reshape_as(z)
            else:
                z, g = z.transpose(0, 1), g.transpose(0, 1)
            live = agent.adapter.get_alive_mask(batch["obs"])
            if "valid_mask" in batch:
                live = live & batch["valid_mask"].bool().unsqueeze(-1)
            mask = live.unsqueeze(-1).float() * agent._pre_tanh_learned_mask.view(1, 1, -1)
            reg_g = 2 * agent.cfg.pre_tanh_l2_weight * z * mask / mask.sum().clamp_min(1)
            q_g = g - reg_g
            row["raw_gradient"] = {
                "total_mean_abs": g.abs().mean().item(),
                "q_component_mean_abs": q_g.abs().mean().item(),
                "regularizer_mean_abs": reg_g.abs().mean().item(),
                "q_component_under1e8_pct": (100 * (q_g.abs() < 1e-8).float().mean()).item(),
                "total_max_abs": g.abs().max().item(),
                "finite": bool(torch.isfinite(g).all()),
            }
        self.rows.append(row)
        print("MATD3_TRACE", json.dumps(row, allow_nan=False), flush=True)

    def update(self, batch):
        if not self.rows:
            self.add(batch)
        self.last_raw = None
        result = self.original_update(batch)
        self.last_batch, self.last_result = batch, result
        if self.agent.update_steps == 1 or self.agent.update_steps % self.every == 0:
            self.add(batch, result)
        self.last_raw = None
        return result

    def close(self):
        if self.last_batch is not None and self.rows[-1]['update'] != self.agent.update_steps:
            self.add(self.last_batch, self.last_result)
        self.handle.remove()
        self.agent.update = self.original_update
        self.last_batch, self.last_result = None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("offline", "online"), required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--world-device", choices=("cpu", "cuda:0"))
    p.add_argument("--warp-cache-dir", type=Path)
    p.add_argument("--experimental-cpu-no-avx", action="store_true")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--data-origin", default="caller_supplied_npz_not_independently_validated")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--weight", type=float, default=0.)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--reward-scale", type=float, default=1.)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--experimental-actor-feature-norm", action="store_true",
                   help="Offline-only paper ablation; not a production checkpoint architecture")
    p.add_argument("--actor-feature-norm", action="store_true",
                   help="Use the checkpoint-aware MATD3 feature-normalization config")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--outer-steps", type=int, default=320)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.every < 1 or a.updates < 1 or a.batch < 1:
        p.error("every, updates, batch must be positive")
    if a.actor_feature_norm and a.experimental_actor_feature_norm:
        p.error("Choose the production feature norm or the experimental hook, not both")
    runner.configure_strict_fp32()
    device = runner.resolve_device(a.device)
    world_device = runner.resolve_device(a.world_device or a.device)
    if a.mode == "offline" and (a.world_device or a.experimental_cpu_no_avx):
        p.error("World overrides apply only to online runs")
    if a.experimental_cpu_no_avx:
        if world_device.type != "cpu" or not a.warp_cache_dir:
            p.error("The experimental CPU guard requires CPU World and a dedicated --warp-cache-dir")
        from experimental_cpu_target_guard import install_cpu_target_guard
        install_cpu_target_guard()
    if a.warp_cache_dir:
        import warp as wp
        wp.config.kernel_cache_dir = str(a.warp_cache_dir)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    report = {
        "schema": "V396_MATD3_MEASURED_PROBE", "args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
        "device": str(device), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_learner": device.type == "cuda",
        "gpu_world": world_device.type == "cuda" and a.mode == "online",
        "world_device": str(world_device) if a.mode == "online" else None,
        "numpy": np.__version__,
        "strict_fp32": torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32,
        "matd3_sha256": digest(inspect.getfile(CanonicalMATD3FP32)),
        "runner_sha256": digest(inspect.getfile(runner)),
        "probe_sha256": digest(__file__),
        "baseline_sources_sha256": runner._baseline_source_digest(),
        "convergence_proven": False,
    }
    if a.experimental_cpu_no_avx:
        report["cpu_target_guard_sha256"] = digest(inspect.getfile(install_cpu_target_guard))
    report["execution_path"] = (
        "fixed_replay_learner" if a.mode == "offline" else
        "real_cpu_world_cuda_learner_with_explicit_transfers" if world_device != device else
        "real_world_and_learner_same_device")
    if a.mode == "offline":
        if a.dataset is None:
            p.error("--dataset is required in offline mode")
        arrays = np.load(a.dataset, allow_pickle=False)
        data = {k: torch.from_numpy(arrays[k]).to(device).flatten(0,1).contiguous() for k in arrays.files}
        data["reward"] = data["reward"].float() * a.reward_scale
        count, agents, obs_dim = data["obs"].shape
        report["dataset_sha256"] = digest(a.dataset)
        report["transitions"] = count
        report["dataset_reward_quantiles"] = np.quantile(arrays["reward"], [0,.01,.1,.5,.9,.99,1]).tolist()
        report["obs_abs_max"] = data["obs"].abs().max().item()
        agent = CanonicalMATD3FP32(num_agents=agents, obs_dim=obs_dim, cont_dim=4, disc_dim=8,
            share_param=True, power_cap_w=.1, p_min_w=.025, p_max_w=.1, device=device,
            pre_tanh_l2_weight=a.weight, actor_lr=a.actor_lr, critic_lr=a.critic_lr,
            actor_feature_norm=a.actor_feature_norm)
        feature_handles = []
        if a.experimental_actor_feature_norm:
            def normalize_features(module, inputs):
                return (torch.nn.functional.normalize(inputs[0], dim=-1, eps=1e-8),)
            for actor in (agent.actor, agent.target_actor):
                feature_handles.append(actor.mlp.net[-1].register_forward_pre_hook(normalize_features))
        trace = Trace(agent, a.every, data["obs"], data.get("valid_mask"))
        assert all(v.dtype == torch.float32 for v in agent.parameters())
        try:
            for _ in range(a.updates):
                indices = torch.randint(0, count, (a.batch,), device=device)
                batch = {k:v[indices] for k,v in data.items()}
                result = agent.update(batch)
            if trace.rows[-1]["update"] != agent.update_steps:
                trace.add(batch, result)
        finally:
            trace.close()
            for handle in feature_handles:
                handle.remove()
        report["effective_learner_config"] = asdict(agent.cfg)
        report["trajectory"] = trace.rows
        report["online_training"] = False
    else:
        if a.experimental_actor_feature_norm:
            p.error("feature normalization is an offline experiment; no production checkpoint is supported")
        if a.reward_scale != 1 or a.actor_lr != 3e-4 or a.critic_lr != 3e-4:
            p.error("offline causal overrides are not supported in the production online probe")
        traces = []
        original_build = runner.build_agent
        original_env = runner._make_env
        configs = []
        def monitored_build(*args, **kwargs):
            agent = original_build(*args, **kwargs)
            assert all(v.dtype == torch.float32 for v in agent.parameters())
            traces.append(Trace(agent, a.every))
            return agent
        def recorded_env(*args, **kwargs):
            if world_device != device:
                if world_device.type != "cpu" or device.type != "cuda" or args:
                    raise ValueError("Only CPU World / CUDA learner bridging is supported")
                from mixed_world_adapter import BridgedWarpCPUEnv
                report["world_bridge_sha256"] = digest(inspect.getfile(BridgedWarpCPUEnv))
                env = BridgedWarpCPUEnv(learner_device=device,
                    num_envs=kwargs["num_envs"], seed=kwargs["seed"],
                    horizon=kwargs["horizon"],
                    learned_ack_power_v392=kwargs["cont_dim"] == 5,
                    strict_host_checks=kwargs.get("strict_host_checks", False),
                    reward_mode=kwargs["reward_mode"])
            else:
                env = original_env(*args, **kwargs)
            configs.append(asdict(env.world.params))
            return env
        runner.build_agent, runner._make_env = monitored_build, recorded_env
        cli = [
            "--algo", "matd3", "--matd3-pre-tanh-l2", str(a.weight),
            "--use-warp-world", "--mode", "single_gpu", "--device", str(device),
            "--num-envs", str(a.envs), "--replay-steps-per-env", str(max(512,a.horizon+2)),
            "--batch-size", str(a.batch), "--outer-steps", str(a.outer_steps),
            "--warmup-outer-steps", str(a.warmup), "--utd", "1",
            "--horizon", str(a.horizon), "--eval-envs", "4",
            "--eval-horizon", str(a.horizon), "--eval-interval", str(a.outer_steps),
            "--eval-tail-silent-steps", "12", "--log-interval", str(a.outer_steps),
            "--seed", str(a.seed)]
        if a.actor_feature_norm:
            cli.append("--matd3-actor-feature-norm")
        args = runner.build_parser().parse_args(cli)
        try:
            summary = runner.run_training_process(args, str(device), a.seed)
        finally:
            for trace in traces:
                trace.close()
            runner.build_agent, runner._make_env = original_build, original_env
        report["run_summary"] = asdict(summary)
        report["trajectory"] = traces[0].rows
        report["effective_learner_config"] = asdict(traces[0].agent.cfg)
        report["world_configs"] = configs
        import warp as wp
        report["warp_runtime"] = {"version": wp.__version__, "path": wp.__file__,
            "cpu_compiler_flags": wp.config.cpu_compiler_flags,
            "kernel_cache_dir": wp.config.kernel_cache_dir}
        report["online_training"] = True
    if device.type == "cuda":
        torch.cuda.synchronize()
        report["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device)/2**20
    report["wall_s"] = time.perf_counter() - start
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("PROBE_COMPLETED", str(a.out), "wall_s", report["wall_s"], flush=True)


if __name__ == "__main__":
    main()

