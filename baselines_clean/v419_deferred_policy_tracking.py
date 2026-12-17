"""Train-only V419 policy persistence: Actor150 for curves, Top20 for selection."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from baselines_clean.unified_e2e_common_v414 import _baseline_source_digest
from baselines_clean.v419_actor_bank import V419ActorBank
from baselines_clean.v419_top20_training import V419TrainingTop20


class V419TrainingPolicyBanks:
    def __init__(self, *, args: Any, agent: Any, obs_dim: int,
                 seed: int, start_step: int, restored_top20: dict | None):
        self.actor_bank = None
        self.top20_bank = None
        if not int(getattr(args,'actor_snapshot_every',0)):
            if getattr(args,'training_top20',False):
                raise ValueError('Top20 requires periodic actor snapshots enabled')
            return
        root = Path(args.checkpoint_dir)
        self.actor_bank = V419ActorBank(
            root / 'actor_bank', algo=str(args.algo), seed=int(seed),
            train_envs=int(args.num_envs), stride=int(args.actor_snapshot_every),
            horizon=int(args.horizon), obs_dim=int(obs_dim),
            cont_dim=int(args.cont_dim), disc_dim=int(args.disc_dim),
            tau=float(args.tau), xy_geometry=str(args.xy_geometry),
            share_param=bool(args.share_param), source_digest=_baseline_source_digest(),
            resume_step=start_step if args.resume_from is not None else None,
            pre_tanh_reg=float(getattr(agent.cfg,"pre_tanh_reg",0.)),
            contact_rule=getattr(args,"contact_rule","v420"))
        if args.resume_from is None:
            self.actor_bank.capture(agent,step=0,updates=0,completed_episodes=0)
        if getattr(args,'training_top20',False):
            self.top20_bank = V419TrainingTop20(
                root/'top20_bank',actor_bank=self.actor_bank,
                min_episodes=int(args.top20_min_episodes),
                restored_state=restored_top20 if args.resume_from is not None else None,
                start_step=int(start_step))

    def consider_window(self, agent:Any, *, step:int, updates:int,
                        window:dict) -> bool:
        if self.top20_bank is None:return False
        return self.top20_bank.consider(agent,step=step,updates=updates,window=window)

    def capture_periodic(self, agent:Any, *, step:int, updates:int,
                         completed_episodes:int) -> bool:
        if self.actor_bank is None or step % self.actor_bank.meta['stride']:
            return False
        return self.actor_bank.capture(agent,step=step,updates=updates,
                                       completed_episodes=completed_episodes)

    def full_checkpoint_state(self) -> dict | None:
        return self.top20_bank.state_dict() if self.top20_bank is not None else None

    def finalize(self, agent:Any, *, step:int, updates:int,
                 completed_episodes:int) -> None:
        if self.actor_bank is not None:
            self.actor_bank.capture(agent,step=step,updates=updates,
                                    completed_episodes=completed_episodes,final=True)
        if self.top20_bank is not None:
            self.top20_bank.finalize(step)
