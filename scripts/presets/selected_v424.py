"""Owner-selected hard boundary and Zhang MAX, with explicit production/smoke budgets."""
import argparse
import math
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import re
from scripts.presets.selected_v423 import SelectedBaselineV423

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SelectedBaselineV424(SelectedBaselineV423):
    schema: str = 'V424_SELECTED_BASELINE_1'
    pre_tanh_reg: float = 0.001
    reward_scale: float = 0.001
    boundary_mode: str = 'hard'
    ds_fusion_mode: str = 'zhang_max'
    horizon: int = 200
    test_episodes: int = 4000
    actor_snapshot_stride: int = 50
    training_stagger_phases: int = 4
    e_max_j: float = 220000.
    battery_drain_enabled: bool = False
    continuous_aoi_penalty_w: float = 10.0
    lambda_b: float = 100.0
    w_aoi: float = 2.0
    matd3_xy_mapping: str = 'box_tanh'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('train', 'evaluate'))
    p.add_argument('--algo', choices=('matd3', 'masac', 'maddpg', 'mappo', 'facmac'), required=True)
    p.add_argument('--config', type=Path, default=ROOT/'configs/baselines/selected_v424.yaml')
    p.add_argument('--profile', choices=('production', 'smoke'), default='production')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--gpu-devices', default='auto')
    p.add_argument('--async-eval-device', default='auto')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--outer-steps', type=int)
    p.add_argument('--target-episodes', type=int)
    p.add_argument('--xy-mapping', choices=('box_tanh',))
    p.add_argument('--checkpoint-dir', type=Path)
    p.add_argument('--bank-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--resume-from', type=Path)
    p.add_argument('--resume-from-hf')
    p.add_argument('--save-full-checkpoint', action='store_true')
    p.add_argument('--session-checkpoint-every', type=int, default=0)
    p.add_argument('--compress-logs', action='store_true')
    p.add_argument('--hf-log-repo')
    p.add_argument('--hf-log-visibility', choices=('public', 'private'), default=None)
    p.add_argument('--hf-run-prefix')
    p.add_argument('--hf-sync-artifacts', action='store_true')
    p.add_argument('--cleanup-after-hf-sync', action='store_true')
    p.add_argument('--wandb-online', action='store_true')
    p.add_argument('--wandb-project', default='uav-v424')
    p.add_argument('--wandb-entity')
    p.add_argument('--w-aoi-v426', type=float, default=0.0)
    p.add_argument('--llm-reward-fn', type=Path, default=None)
    p.add_argument('--allow-telemetry-source-drift', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    try:
        config = SelectedBaselineV424.load(args.config)
        if args.phase == 'evaluate' and args.xy_mapping is not None:
            raise ValueError('Evaluation reads the action mapping from its actor bank')
        if args.profile == 'production' and not re.fullmatch(r'cuda(?::(?:0|[1-9][0-9]*))?', args.device):
            raise ValueError('Production requires CUDA; select --profile smoke for reduced CPU tests')
        if args.wandb_online and not (args.wandb_project or '').strip():
            raise ValueError('W&B online delivery requires a non-empty --wandb-project')
        if args.phase == 'train':
            if args.bank_dir is not None or args.output_dir is not None or args.allow_telemetry_source_drift:
                raise ValueError('Train does not accept --bank-dir, --output-dir, or --allow-telemetry-source-drift')
            if args.checkpoint_dir is None:
                raise ValueError('Train requires --checkpoint-dir')
            if args.outer_steps is None and args.target_episodes is None:
                raise ValueError('Train requires positive --target-episodes or --outer-steps')
            if args.outer_steps is not None and args.outer_steps < 1:
                raise ValueError('--outer-steps must be >= 1')
            if args.target_episodes is not None and args.target_episodes < 1:
                raise ValueError('--target-episodes must be >= 1')
            if args.resume_from is not None and args.resume_from_hf:
                raise ValueError('Specify either --resume-from or --resume-from-hf, not both')
            if args.seed is not None and args.seed < 0:
                raise ValueError('--seed must be >= 0')
            if args.session_checkpoint_every < 0:
                raise ValueError('--session-checkpoint-every must be >= 0')
            if not math.isfinite(args.w_aoi_v426) or args.w_aoi_v426 < 0.0:
                raise ValueError('--w-aoi-v426 must be a finite number >= 0.0')
            if args.resume_from_hf is not None and not str(args.resume_from_hf).strip():
                raise ValueError('--resume-from-hf must be a non-empty repository ID')
            if args.llm_reward_fn is not None and not Path(args.llm_reward_fn).is_file():
                raise ValueError(f'--llm-reward-fn file does not exist: {args.llm_reward_fn}')
        else:
            if (any(v is not None for v in (args.outer_steps, args.target_episodes, args.checkpoint_dir, args.resume_from, args.resume_from_hf, args.llm_reward_fn))
                    or args.save_full_checkpoint or args.session_checkpoint_every != 0
                    or not math.isfinite(args.w_aoi_v426) or args.w_aoi_v426 != 0.0):
                raise ValueError('Evaluate does not accept training flags')
            if args.bank_dir is None or args.output_dir is None:
                raise ValueError('Evaluate requires --bank-dir and --output-dir')
        if (args.hf_sync_artifacts or args.cleanup_after_hf_sync) and not (args.hf_log_repo or '').strip():
            raise ValueError('--hf-sync-artifacts/--cleanup-after-hf-sync require --hf-log-repo')
        if args.hf_log_visibility == 'public' and not args.hf_log_repo:
            raise ValueError('Public log delivery requires an explicit repository')
        if args.hf_log_visibility is None:
            args.hf_log_visibility = 'public' if args.hf_log_repo else 'private'
    except (ValueError, OSError) as error:
        p.error(str(error))
    if args.dry_run:
        print(json.dumps(dict(status='PLAN_ONLY', baseline=asdict(config),
            reduced_smoke=args.profile == 'smoke', phase=args.phase,
            device=args.device, gpu_devices=args.gpu_devices,
            async_eval_device=args.async_eval_device), indent=2))
        return 0
    if args.phase == 'train':
        from baselines_clean.training_v424 import run
    else:
        from scripts.eval_pool4000.pipeline_v424 import run
    run(args, config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
