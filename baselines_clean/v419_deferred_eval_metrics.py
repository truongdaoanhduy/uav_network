"""Read-only paired V419 validation/test recorder for canonical real Warp world.

Records the FIRST terminal state of each world; never reads after-reset
snapshots or calls a gradient update. Uses the existing V419 C3/PDR/Delay
kernels and the production evaluate_vectorized() rollout semantics.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from zhang_xue.gpu.state_v67 import wp
from baselines_clean.v419_fig10_capture import (
    _capture_fig10_pre_reset_v419, _capture_gcs_network_pre_reset_v419,
)


class V419EvalProbe:
    def __init__(self, env:Any):
        self.env=env
        self.original_step=env.step
        from baselines_clean.rollout_diagnostics_v420 import RolloutDiagnosticsV420
        self.diagnostics=RolloutDiagnosticsV420(env)
        self.diag_sums={};self.diag_last={}
        self.n=int(env.num_envs)
        self.device=env.device
        self.seen=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        self.capture_done=torch.zeros(self.n,dtype=torch.uint8,device=self.device)
        self.warp_capture_done=wp.from_torch(self.capture_done)
        self.returns=torch.zeros(self.n,dtype=torch.float32,device=self.device)
        self.lengths=torch.zeros(self.n,dtype=torch.int32,device=self.device)
        self.aoi_valid_steps=torch.zeros_like(self.lengths)
        self.safety=torch.zeros(self.n,dtype=torch.float32,device=self.device)
        self.fp=torch.zeros(self.n,dtype=torch.float32,device=self.device)
        self.tp=torch.zeros(self.n,dtype=torch.float32,device=self.device)
        self.uncertainty=torch.zeros(self.n,dtype=torch.float32,device=self.device)
        self.network=torch.full((self.n,7),-1,dtype=torch.int64,device=self.device)
        w=env.world
        self.target_count=int(getattr(getattr(w,'params',None),'num_targets',25))
        self.num_cells=int(getattr(getattr(w,'params',None),'num_cells',400))
        self.warp_tp=wp.zeros(self.n,dtype=wp.float32,device=w.device)
        self.warp_u=wp.zeros(self.n,dtype=wp.float32,device=w.device)
        self.warp_network=wp.zeros((self.n,7),dtype=wp.int64,device=w.device)
        env.step=self._step

    def _step(self,*args,**kwargs):
        if kwargs.get('auto_reset',None) is not False:
            raise ValueError('Deferred validation must NEVER auto-reset')
        out=self.original_step(*args,**kwargs)
        _,reward,_,_,done,info=out
        active=~self.seen
        valid_aoi=active & (info['aoi_valid_uavs']>0)
        self.aoi_valid_steps.add_(valid_aoi.to(torch.int32))
        self.returns.add_(reward*active.to(reward.dtype))
        self.lengths.add_(active.to(torch.int32))
        self.safety.add_((info['collision_uav_events']+info['oob_uav_events'])
                         *active.to(torch.float32))
        new_done=done.to(torch.bool)&active
        self.capture_done.copy_(new_done)
        # No host sync per step; read-only Warp captures gated by done[e].
        w=self.env.world
        with self.env._warp_scope():
            b=w.buffers
            self.diagnostics.capture(self.warp_capture_done)
            for key,value in self.diagnostics.step_values(info).items():
                is_f64=key in ('net_gcs_delay_us_events','net_ss_gcs_delay_us_events')
                acc_val=value.to(torch.float64) if is_f64 else value
                if key not in self.diag_sums:self.diag_sums[key]=torch.zeros_like(acc_val)
                mask=valid_aoi if key=='env_aoi' else active
                self.diag_sums[key].add_(torch.where(mask,acc_val,torch.zeros_like(acc_val)))
                self.diag_last[key]=torch.where(active,value,self.diag_last.get(key,torch.zeros_like(value)))
            confirmed=b['gcs_tp_active'] if w.params.enable_tp_unlatch else b['gcs_tp']
            w._launch(_capture_fig10_pre_reset_v419,self.n,[
                w.network.state,self.warp_capture_done,b['episode_step'],b['truth'],confirmed,
                self.warp_tp,self.warp_u,float(w.logmf),float(w.params.ds_aoi_eta),
                int(w.params.static_raw_count),int(w.params.zhang_max_fusion_v364),
            ])
            w._launch(_capture_gcs_network_pre_reset_v419,self.n,[
                w.network.state,self.warp_capture_done,self.warp_network,
            ])
            tp=wp.to_torch(self.warp_tp)
            unc=wp.to_torch(self.warp_u)
            net=wp.to_torch(self.warp_network)
            gcs_fp=wp.to_torch(b['gcs_fp_ever']).to(torch.float32).sum(-1)
            self.tp=torch.where(new_done,tp,self.tp)
            self.uncertainty=torch.where(new_done,unc,self.uncertainty)
            self.fp=torch.where(new_done,gcs_fp,self.fp)
            self.network=torch.where(new_done[:,None],net,self.network)
        self.seen |=done.to(torch.bool)
        return out

    def close(self):
        self.env.step=self.original_step

    def result(self)->dict:
        d=self.seen.detach().cpu().tolist()
        if not all(d):
            raise RuntimeError(f'Incomplete validation/test rollouts: {sum(d)}/{len(d)} done')
        state=torch.stack([self.returns,self.lengths,self.safety,self.fp,self.tp,self.uncertainty],dim=-1)
        data=state.detach().cpu().tolist()
        net=self.network.detach().cpu().tolist()
        sums={key:value.detach().cpu().tolist() for key,value in self.diag_sums.items()}
        lasts={key:value.detach().cpu().tolist() for key,value in self.diag_last.items()}
        aoi_steps=self.aoi_valid_steps.detach().cpu().tolist()
        episodes=[]
        for i,(a,n) in enumerate(zip(data,net)):
            ret,length,safety,fp,tp,unc=a
            offered,received,delay_us,pending,invalid,enabled,arrived=[int(x) for x in n]
            if (enabled!=1 or min(offered,received,delay_us,pending,arrived)<0
                    or received>offered or received>arrived or invalid not in (0,1)
                    or not (0<=tp<=self.target_count and 0<=unc<=float(self.num_cells)+0.01)):
                raise RuntimeError(f'Invalid real GCS terminal packet/DS state in eval world {i}')
            valid=invalid==0
            mature=valid and pending==0 and offered>0
            row=dict(world_id=i,episode_return=float(ret),episode_length=int(length),
                     gcs_true_targets=float(tp),gcs_false_positive_cells=float(fp),
                     gcs_uncertainty_sum=float(unc),safety_uav_step_events=float(safety),
                     gcs_data_offered=offered,gcs_data_received=received,
                     gcs_data_unique_arrivals=arrived,gcs_data_delay_sum_us=delay_us,
                     gcs_pending_cohorts=pending,gcs_cohort_valid=valid,
                     gcs_cohort_matured=mature,
                     gcs_matured_pdr_pct=100*received/offered if mature else None,
                     gcs_e2e_delay_ms=delay_us/(1000*arrived) if valid and arrived else None)
            row['diagnostics']={
                ('final_' if key in ('gcs_false_positive_cells','battery_empty_uavs',
                 'local_any_uav_true_targets','local_uav_uncertainty_sum_mean','local_gcs_target_gap')
                 else 'mean_step_' if key in ('env_aoi','env_alive_count') else 'sum_')+key:
                (None if key=='env_aoi' and not aoi_steps[i] else
                 float(lasts[key][i] if key in ('gcs_false_positive_cells','battery_empty_uavs',
                 'local_any_uav_true_targets','local_uav_uncertainty_sum_mean','local_gcs_target_gap')
                 else (values[i]/aoi_steps[i] if aoi_steps[i] else None) if key=='env_aoi'
                 else values[i]/max(length,1) if key=='env_alive_count' else values[i]))
                for key,values in sums.items()}
            row['aoi_valid_steps']=int(aoi_steps[i])
            if any(v is not None and isinstance(v,float) and not math.isfinite(v) for v in row.values()):
                raise RuntimeError('Nonfinite validation/test metric')
            episodes.append(row)
        return summarize_episode_rows(episodes, target_count=self.target_count)


def summarize_episode_rows(rows:list[dict],*,target_count:int=25)->dict:
    if not rows:
        raise ValueError('Empty validation/test episode records')
    count=len(rows)
    def mean(key):return sum(float(r[key]) for r in rows)/count
    matured=[r for r in rows if r['gcs_cohort_matured']]
    offered=sum(r['gcs_data_offered'] for r in matured)
    rec=sum(r['gcs_data_received'] for r in matured)
    valid_delivery=[r for r in rows if r['gcs_cohort_valid'] and r['gcs_data_unique_arrivals']]
    arrived=sum(r['gcs_data_unique_arrivals'] for r in valid_delivery)
    delay=sum(r['gcs_data_delay_sum_us'] for r in valid_delivery)
    diagnostics={}
    for key in sorted({key for r in rows for key in r.get('diagnostics',{})}):
        values=[r.get('diagnostics',{}).get(key) for r in rows]
        valid=[v for v in values if v is not None]
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)
               for v in valid):raise ValueError('Invalid episode diagnostic: '+key)
        diagnostics[key]=sum(valid)/len(valid) if valid else None
    from baselines_clean.episode_summary_v421 import episode_summary
    return dict(**episode_summary(rows,target_count=target_count),completed_episodes=count,mean_episode_return=mean('episode_return'),
        mean_gcs_true_targets=mean('gcs_true_targets'),
        mean_gcs_false_positive_cells=mean('gcs_false_positive_cells'),
        mean_gcs_uncertainty_sum=mean('gcs_uncertainty_sum'),
        mean_safety_uav_step_events=mean('safety_uav_step_events'),
        gcs_matured_pdr_pct=100.0*rec/offered if offered else None,
        gcs_e2e_delay_ms=delay/(1000.0*arrived) if arrived else None,
        matured_valid_episodes=len(matured),matured_valid_offered=offered,
        matured_valid_received=rec,valid_delivered_data=arrived,
        valid_delivered_delay_sum_us=delay,
        invalid_cohort_episodes=sum(not r['gcs_cohort_valid'] for r in rows),
        pending_packets_at_cutoff=sum(r['gcs_pending_cohorts'] for r in rows),
        diagnostics=diagnostics,
        episode_records=rows)
