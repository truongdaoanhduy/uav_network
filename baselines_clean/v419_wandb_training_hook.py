"""Durable training diagnostics; optional W&B delivery uses the same local points."""
from __future__ import annotations

import json
import os
from numbers import Real
from pathlib import Path
from typing import Any

import torch
from baselines_clean.journal_v420 import read_jsonl_lines,replace_jsonl,append_records
from baselines_clean.compressed_journal_v420 import has_archives
from baselines_clean.v419_wandb_three_sections import (
    ThreeSectionWandb,TRAIN_DIAGNOSTICS,count_trainable_params,training_point,
)


class V419WandbTrainingHook:
    def __init__(self,args:Any,*,seed:int,start_step:int,device:torch.device):
        self.reporter=None
        self.root=Path(args.checkpoint_dir) if args.checkpoint_dir is not None else None
        self.path=self.root/'training_diagnostics.jsonl' if self.root is not None else None
        self.start_step=int(start_step)
        self.rollout=None
        self.archiver=None
        self.args=args
        self.replay=None
        self.agent=None
        self.sums={k:torch.zeros((),device=device,dtype=torch.float64)
                   for k in ('critic_loss','actor_loss',*TRAIN_DIAGNOSTICS)}
        self.weights={k:torch.zeros_like(v) for k,v in self.sums.items()}
        if self.path is not None:
            self.root.mkdir(parents=True,exist_ok=True)
            rows=read_jsonl_lines(self.path,repair_tail=True)
            kept=[line for line in rows if json.loads(line)['step']<=start_step]
            if kept!=rows:replace_jsonl(self.path,kept)
        if bool(getattr(args,'wandb_online',False)):
            from scripts.v419_wandb_three_sections import local_phase_data
            self.reporter=ThreeSectionWandb(self.root,project=str(args.wandb_project),
                entity=args.wandb_entity,algo=str(args.algo),seed=int(seed),
                mode=str(args.wandb_mode),training_resume_step=int(start_step),
                config={k:getattr(args,k) for k in (
                    "num_envs","batch_size","utd","tau","horizon","warmup_outer_steps",
                    "replay_capacity","xy_geometry","share_param","actor_snapshot_every","pre_tanh_reg")
                    if hasattr(args,k)})
            if (self.path is not None and (self.path.exists() or has_archives(self.path))) or (
                    (self.root/'fig10_training_windows.jsonl').exists()
                    or has_archives(self.root/'fig10_training_windows.jsonl')):
                for point in local_phase_data(self.root,phase='training')['training']:
                    self.reporter.emit_training(point)

    def attach(self,env,replay,agent):
        self.replay,self.agent=replay,agent
        if self.reporter is not None:
            n_params=count_trainable_params(agent)
            if n_params>0:self.reporter.set_num_param(n_params)
        env._training_diagnostic_hook_v421=self
        if getattr(self.args,'compress_logs',False) or getattr(self.args,'hf_log_repo',None):
            from baselines_clean.log_archiver_v420 import LogArchiverV420
            self.archiver=LogArchiverV420(self.root,repo_id=getattr(self.args,'hf_log_repo',None),
                repo_visibility=getattr(self.args,'hf_log_visibility','private'),
                prefix=getattr(self.args,'hf_run_prefix',None),
                minimum_bytes=getattr(self.args,'log_archive_bytes',8*1024*1024),
                upload_interval_s=getattr(self.args,'hf_upload_interval_s',180))
        if hasattr(env,'world'):
            from baselines_clean.rollout_diagnostics_v420 import RolloutDiagnosticsV420
            self.rollout=RolloutDiagnosticsV420(env,wrap_reset=True)
        restored=getattr(env,'_training_diagnostics_restored_v421',None)
        if restored is not None:self.load_state_dict(restored)

    def state_dict(self):
        return dict(schema='V421_TRAIN_DIAGNOSTIC_STATE_1',start_step=self.start_step,
            sums={k:v.detach().cpu().clone() for k,v in self.sums.items()},
            weights={k:v.detach().cpu().clone() for k,v in self.weights.items()},
            previous=({k:v.detach().cpu().clone() for k,v in self.rollout.previous.items()}
                      if self.rollout is not None else {}))

    def load_state_dict(self,state):
        from baselines_clean.diagnostic_state_v421 import validate_diagnostic_state
        validate_diagnostic_state(state,num_envs=self.rollout.env.num_envs if self.rollout else 0,
                                  keys=self.sums,warp=self.rollout is not None)
        self.start_step=state['start_step']
        for field in ('sums','weights'):
            for key,value in getattr(self,field).items():value.copy_(state[field][key].to(value.device))
        if self.rollout is not None:
            self.rollout.previous={k:v.to(self.rollout.env.device).clone() for k,v in state['previous'].items()}

    def observe(self,info,*,env_mask=None):
        if self.rollout is not None:
            terminal={'gcs_false_positive_cells','battery_empty_uavs','local_any_uav_true_targets',
                      'local_uav_uncertainty_sum_mean','local_gcs_target_gap'}
            values=self.rollout.step_values(info)
            em=env_mask.to(device=self.rollout.terminal_mask.device,dtype=torch.bool) if env_mask is not None else None
            for key,value in values.items():
                v64=value.to(dtype=torch.float64)
                if key in terminal or key.startswith('terminal_'):
                    mask=self.rollout.terminal_mask if em is None else (self.rollout.terminal_mask & em)
                elif key=='env_aoi':
                    valid=info.get('aoi_valid_uavs',values.get('env_alive_count'))
                    if valid is None:raise ValueError('AoI diagnostic requires an alive-UAV count')
                    mask=(valid>0) if em is None else ((valid>0) & em)
                else:
                    if em is None:
                        self.sums[key].add_(v64.sum())
                        self.weights[key].add_(float(v64.numel()))
                        continue
                    mask=em
                # Episode outcomes use completed episodes as denominator. AoI
                # excludes worlds whose all-dead sentinel is not an observation.
                self.sums[key].add_(torch.where(mask,v64,torch.zeros_like(v64)).sum())
                self.weights[key].add_(mask.to(dtype=torch.float64).sum())

    def update(self,learner_metrics:dict)->None:
        for key,total in self.sums.items():
            if key=='actor_loss' and not learner_metrics.get('actor_updated',True):continue
            value=learner_metrics.get(key)
            if isinstance(value,torch.Tensor):
                if value.numel()!=1:raise ValueError('Diagnostic must be scalar: '+key)
                scalar=value.detach().to(device=total.device,dtype=total.dtype).reshape(())
            elif isinstance(value,Real) and not isinstance(value,bool):scalar=float(value)
            else:continue
            if key in ('q1_mean','q2_mean','target_q_mean','td_error_abs_mean','q_gap_abs_mean') and 'critic_valid_samples' in learner_metrics:
                count=torch.as_tensor(learner_metrics['critic_valid_samples'],device=total.device,
                                      dtype=total.dtype).detach().reshape(())
                total.add_(torch.where(count>0,scalar*count,torch.zeros_like(count)))
                self.weights[key].add_(count)
            else:
                total.add_(scalar)
                self.weights[key].add_(1)

    def extra_tensors(self)->list[torch.Tensor]:
        return [total/self.weights[key].clamp_min(1) for key,total in self.sums.items()]+list(self.weights.values())

    def finish_window(self,measured:list[float])->dict[str,float]:
        size=len(self.sums)
        if len(measured)!=2*size:raise ValueError('Diagnostic readout dimension mismatch')
        values={key:measured[i] for i,key in enumerate(self.sums) if measured[size+i]>0}
        for key,total in self.sums.items():total.zero_();self.weights[key].zero_()
        return values

    def publish_training(self,window:dict,*,step:int,critic:float|None,actor:float|None,
                         reward:float,sps:float,updates:int,diagnostics:dict):
        extras={key:value for key,value in diagnostics.items() if key not in ('critic_loss','actor_loss')}
        if self.replay is not None and hasattr(self.replay,'boundary_telemetry'):
            extras.update({'replay_'+k:v for k,v in self.replay.boundary_telemetry().items()})
        if self.agent is not None:
            extras.update(obs_normalization_enabled=float(hasattr(self.agent,'obs_norm')),
                          reward_normalization_enabled=float(hasattr(self.agent,'rew_norm')))
        from baselines_clean.network_metrics_v425 import (
            resolve_initial_uncertainty,resolve_packet_ttl_ms,resolve_total_targets,
        )
        _env=getattr(self.rollout,'env',None)
        _w=getattr(_env,'world',None)
        _h=getattr(_env,'horizon',None) or getattr(getattr(_w,'params',None),'horizon',None)
        point=training_point({'train_outer_step_end':step,**window},step=step,
            critic_loss=critic,actor_loss=actor,step_reward=reward,
            sps=sps,updates=updates,extra=extras,
            total_targets=resolve_total_targets(world=_w),
            packet_ttl_ms=resolve_packet_ttl_ms(world=_w),
            initial_uncertainty=resolve_initial_uncertainty(world=_w),
            horizon=(int(_h) if _h and int(_h)>0 else None))
        if self.path is not None:
            record=dict(schema='V421_TRAINING_DIAGNOSTICS_1',step=int(step),
                        window_start_step=self.start_step+1,point=point)
            append_records(self.path,[record])
        self.start_step=int(step)
        if self.reporter is not None:self.reporter.emit_training(point)
        if self.archiver is not None:self.archiver.notify()

    def close(self):
        if self.rollout is not None:self.rollout.close()
        if self.reporter is not None:self.reporter.close()
        if self.archiver is not None:self.archiver.close()
