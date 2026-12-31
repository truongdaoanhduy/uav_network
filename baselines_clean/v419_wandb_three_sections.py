"""V419 W&B scalar-only, 3 sections in ONE run: Training, Evaluation, Test.

W&B history is not the forensic source of truth: JSONL on disk remains that.
No model, source code, console capture, artifacts, raw JSONL or per-world
records are uploaded. Test distributions are compact histograms (not files).
Only Actor150 Val100 feeds Evaluation; Top20 is for selection *only*.
"""
from __future__ import annotations

import json
import math
import os
import time
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from baselines_clean.v419_actor_bank import _atomic_json
from baselines_clean.rollout_diagnostics_v420 import ENV_DIAGNOSTICS
from baselines_clean.wandb_delivery_v420 import SafeWandbDeliveryV420
from baselines_clean.network_metrics_v425 import ONLINE_TEST_KEYS, online_history, DERIVED_NET_KEYS, WANDB_NET_KEYS, compute_derived_network_metrics
from baselines_clean.wandb_curves_v425 import (
    compute_test_table1_scalars, extract_eval_network_scalars, extract_test_percentile_rows, extract_train_network_scalars,
)

SCHEMA='V419_WANDB_PLOTS_THREE_SECTIONS_1'
SECTIONS=('Training','Evaluation','Test')
TRAIN_KEYS={
    'mean_episode_length':'episode_length',
    'std_episode_return':'episode_return_std',
    'episode_return_p25':'episode_return_p25',
    'episode_return_median':'episode_return_median',
    'episode_return_p75':'episode_return_p75',
    'full15_success_rate':'full15_success_rate',
    'mean_episode_return':'episode_return',
    'mean_gcs_true_targets':'gcs_confirmed_targets',
    'mean_gcs_false_positive_cells':'gcs_false_positive_cells',
    'mean_gcs_uncertainty_sum':'gcs_uncertainty_sum',
    'mean_safety_uav_step_events':'safety_violations',
    'mean_gcs_matured_pdr_pct':'gcs_matured_pdr_pct',
    'mean_gcs_e2e_delay_ms':'gcs_e2e_delay_ms',
}
EVAL_KEYS={
    'mean_episode_length':'episode_length',
    'std_episode_return':'episode_return_std',
    'episode_return_p25':'episode_return_p25',
    'episode_return_median':'episode_return_median',
    'episode_return_p75':'episode_return_p75',
    'full15_success_rate':'full15_success_rate',
    'mean_episode_return':'episode_return',
    'mean_gcs_true_targets':'gcs_confirmed_targets',
    'mean_gcs_false_positive_cells':'gcs_false_positive_cells',
    'mean_gcs_uncertainty_sum':'gcs_uncertainty_sum',
    'mean_safety_uav_step_events':'safety_violations',
    'gcs_matured_pdr_pct':'gcs_matured_pdr_pct',
    'gcs_e2e_delay_ms':'gcs_e2e_delay_ms',
}
TRAIN_DIAGNOSTICS=(
    'q1_mean','q2_mean','target_q_mean',
    'actor_rl_loss','actor_pre_tanh_penalty','actor_pre_tanh_regularization',
    'pre_tanh_xy_abs_mean','pre_tanh_xy_abs_max','pre_tanh_xy_zero_grad_frac',
    'alpha_c','alpha_d','entropy_c','entropy_d',
    'critic_grad_norm','critic_grad_norm_max','actor_grad_norm','actor_grad_norm_max',
    'td_error_abs_mean','q_gap_abs_mean','pre_tanh_sat_frac','xy_action_abs_mean',
    'alive_uav_steps','health_exposure_valid','oob_per_100_alive_steps',
    'collision_per_100_alive_steps','policy_probe_alive_count',
    'policy_probe_xy_projection_rate','policy_probe_radial_sat_rate','bn_running_stats_rms_drift',
    'xy_action_std','rf_hello_power_w','rf_data_power_w','rf_ack_power_w','silent_action_frac',
    *ENV_DIAGNOSTICS,'obs_normalization_enabled','reward_normalization_enabled',
    'replay_boundary_capacity','replay_boundary_ptr','replay_boundary_overflow_count',
    'replay_boundary_utilization','replay_last_valid_sample_ratio','replay_samples_drawn',
    'replay_pre_resample_overwritten_rate','replay_post_resample_invalid_rate',
)
# Preserve local spool compatibility. online_history filters SDK writes.
WANDB_EVAL_CORE=(
    'episode_return','gcs_confirmed_targets','gcs_uncertainty_sum','safety_violations',
    'gcs_matured_pdr_pct','gcs_e2e_delay_ms',*WANDB_NET_KEYS,
)
WANDB_TEST_CORE=(
    'episode_return','gcs_confirmed_targets','gcs_uncertainty_sum','safety_violations',
    'gcs_matured_pdr_pct','ss_gcs_pdr_pct','pdr_weighted_pct','gcs_e2e_delay_ms','e2e_delay_ms_p95','avg_hops',
    *WANDB_NET_KEYS,
)
WANDB_ESSENTIAL_CORE=WANDB_EVAL_CORE
WANDB_ESSENTIAL_KEYS=frozenset(
    {'training_episodes','env_step','test_percentile','Training/vector_step','Training/critic_loss','Training/actor_loss',
     'Evaluation/vector_step','Test/best_actor_step','Test/heldout_episodes',
     'Test/cdf_pdr_pct','Test/cdf_e2e_delay_ms'}
    |{'Training/'+k for k in WANDB_EVAL_CORE}
    |{'Evaluation/'+k for k in WANDB_EVAL_CORE}
    |{'Test/'+k for k in WANDB_TEST_CORE}
)


def filter_essential_wandb_payload(point:dict)->dict:
    return {k:v for k,v in point.items() if k in WANDB_ESSENTIAL_KEYS}


TEST_DIST_FIELDS={
    'episode_return':'episode_return_distribution',
    'gcs_true_targets':'gcs_confirmed_targets_distribution',
    'gcs_uncertainty_sum':'gcs_uncertainty_distribution',
    'safety_uav_step_events':'safety_distribution',
    'gcs_false_positive_cells':'false_positive_distribution',
    'gcs_matured_pdr_pct':'matured_pdr_distribution',
    'gcs_e2e_delay_ms':'e2e_delay_distribution',
}


def scalar(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(float(value)):
        raise ValueError(f'Invalid plot scalar {name}')
    return float(value)


def training_point(window:dict, *,step:int, critic_loss:float|None=None,
                   actor_loss:float|None=None, step_reward:float|None=None,
                   sps:float|None=None,updates:int|None=None,
                   extra:dict[str,float]|None=None,total_targets:float|None=None,
                   packet_ttl_ms:float|None=None,initial_uncertainty:float|None=None,
                   horizon:int|None=None)->dict:
    if step!=int(window['train_outer_step_end']) or step<1:
        raise ValueError('Training W&B point must match completed log window')
    pt={'Training/vector_step':step}
    for key,target in TRAIN_KEYS.items():
        v=scalar(window.get(key),name=key)
        if v is not None:
            pt['Training/'+target]=v
    optional={'critic_loss':critic_loss,'actor_loss':actor_loss,
              'step_reward_mean':step_reward,'throughput_transitions_per_s':sps,
              'optimizer_updates':updates,
              'completed_episodes_total':window.get('cumulative_completed_episodes'),
              'completed_episodes_window':window.get('completed_episodes'),
              'matured_cohort_episodes':window.get('matured_valid_episodes'),
              'matured_offered_packets':window.get('matured_valid_offered'),
              'matured_received_packets':window.get('matured_valid_received'),
              'pending_packets_at_cutoff':window.get('pending_packets_at_cutoff'),
              'invalid_cohort_episodes':window.get('invalid_cohort_episodes')}
    if extra:
        if set(extra)-set(TRAIN_DIAGNOSTICS):
            raise ValueError('Unsupported training diagnostics: '+repr(set(extra)-set(TRAIN_DIAGNOSTICS)))
        optional.update(extra)
    for target,value in optional.items():
        v=scalar(value,name=target)
        if v is not None:pt['Training/'+target]=v
    derived_kw:dict[str,Any]={}
    if total_targets is not None:derived_kw['total_targets']=total_targets
    if packet_ttl_ms is not None:derived_kw['packet_ttl_ms']=packet_ttl_ms
    if initial_uncertainty is not None:derived_kw['initial_uncertainty']=initial_uncertainty
    h_eff=int(horizon) if horizon is not None and not isinstance(horizon,bool) and int(horizon)>0 else None
    if h_eff is not None:derived_kw['default_episode_length']=float(h_eff)
    for k,v in compute_derived_network_metrics(window,step_extra=extra,**derived_kw).items():pt['Training/'+k]=v
    for nk,nv in extract_train_network_scalars(extra,horizon=h_eff or 200).items():pt['Training/'+nk]=nv
    return pt


def evaluation_points(plot_rows:list[dict],*,total_targets:float|None=None,
                      packet_ttl_ms:float|None=None,initial_uncertainty:float|None=None,
                      horizon:int|None=None)->list[dict]:
    """Caller MUST validate Actor150 manifest + Val100 source before calling."""
    result=[]
    last=-1
    for record in plot_rows:
        step=int(record['vector_step'])
        if step<=last or step<0:
            raise ValueError('Evaluation vector steps not strictly ascending')
        last=step
        m=record['metrics']
        point={'Evaluation/vector_step':step}
        for src,name in EVAL_KEYS.items():
            v=scalar(m.get(src),name=src)
            if v is not None:point['Evaluation/'+name]=v
        for src,name in (
            ('matured_valid_episodes','matured_cohort_episodes'),
            ('matured_valid_offered','matured_offered_packets'),
            ('matured_valid_received','matured_received_packets'),
            ('pending_packets_at_cutoff','pending_packets_at_cutoff'),
            ('invalid_cohort_episodes','invalid_cohort_episodes'),
        ):
            v=scalar(m.get(src),name=src)
            if v is not None:point['Evaluation/'+name]=v
        for key,value in m.get('diagnostics',{}).items():
            v=scalar(value,name=key)
            if v is not None:point['Evaluation/'+key]=v
        derived_kw:dict[str,Any]={}
        if total_targets is not None:derived_kw['total_targets']=total_targets
        if packet_ttl_ms is not None:derived_kw['packet_ttl_ms']=packet_ttl_ms
        if initial_uncertainty is not None:derived_kw['initial_uncertainty']=initial_uncertainty
        h_eff=int(horizon) if horizon is not None and not isinstance(horizon,bool) and int(horizon)>0 else 200
        for nk,nv in extract_eval_network_scalars(m,diagnostics=m.get('diagnostics'),horizon=h_eff).items():point['Evaluation/'+nk]=nv
        for k,v in compute_derived_network_metrics(m,diagnostics=m.get('diagnostics'),**derived_kw).items():point['Evaluation/'+k]=v
        result.append(point)
    return result


def build_test_payload(test_record:dict,best_record:dict,*,wandb_module:Any,
                       total_targets:float|None=None,packet_ttl_ms:float|None=None,
                       initial_uncertainty:float|None=None,horizon:int|None=None)->dict:
    """One KPI/one best step + six histogram panels from *1000* heldout worlds.

    Only histogram *bins/counts* leave the machine, never test JSONL or raw
    per-world rows. Null PDR/Delay worlds are excluded from those histograms.
    """
    from scripts.v419_deferred_val100_test1000 import _verify_aggregates,TEST_SEED
    req_eps=int(test_record['requested_episodes'])
    if test_record['eval_seed_base']!=TEST_SEED or req_eps not in (1000,4000):
        raise ValueError('W&B Test panel requires genuine held-out Test1000/Test4000')
    if test_record['actor_sha256']!=best_record['best_actor_sha256'] or (
            test_record['vector_step']!=best_record['best_actor_step']):
        raise ValueError('Test Actor does not match predeclared validation best')
    _verify_aggregates(test_record,expected_count=req_eps)
    metrics=test_record['metrics']
    pt={'Test/best_actor_step':int(best_record['best_actor_step']),
        'Test/heldout_episodes':float(req_eps)}
    for src,name in EVAL_KEYS.items():
        v=scalar(metrics.get(src),name=src)
        if v is not None:pt['Test/'+name]=v
    for src,name in (
        ('matured_valid_episodes','matured_cohort_episodes'),
        ('matured_valid_offered','matured_offered_packets'),
        ('matured_valid_received','matured_received_packets'),
        ('valid_delivered_data','received_for_delay_count'),
        ('pending_packets_at_cutoff','pending_packets_at_cutoff'),
        ('invalid_cohort_episodes','invalid_cohort_episodes')):
        v=scalar(metrics.get(src),name=src)
        if v is not None:pt['Test/'+name]=v
    for key,value in metrics.get('diagnostics',{}).items():
        v=scalar(value,name=key)
        if v is not None:pt['Test/'+key]=v
    derived_kw:dict[str,Any]={}
    if total_targets is not None:derived_kw['total_targets']=total_targets
    if packet_ttl_ms is not None:derived_kw['packet_ttl_ms']=packet_ttl_ms
    if initial_uncertainty is not None:derived_kw['initial_uncertainty']=initial_uncertainty
    h_eff=int(horizon) if horizon is not None and not isinstance(horizon,bool) and int(horizon)>0 else 200
    for k,v in compute_derived_network_metrics(metrics,diagnostics=metrics.get('diagnostics'),**derived_kw).items():pt['Test/'+k]=v
    rows=metrics['episode_records']
    for k,v in compute_test_table1_scalars(metrics,rows,horizon=h_eff).items():pt['Test/'+k]=v
    cdf_rows=extract_test_percentile_rows(rows)
    if cdf_rows:pt['Test/_cdf_rows']=cdf_rows
    return pt



def resolve_kaggle_account(config: dict | None = None) -> str:
    raw = (config or {}).get('kaggle_account') or os.environ.get('KAGGLE_ACCOUNT') or os.environ.get('KAGGLE_USERNAME') or ''
    cleaned = str(raw).strip().replace(' ', '_')
    return cleaned or 'local'


def default_wandb_run_name(algo: str, seed: int, kaggle_account: str = 'local', horizon: int | None = None) -> str:
    env_name = os.environ.get('WANDB_RUN_NAME', '').strip()
    if env_name:
        return env_name
    tag = str(algo).upper()
    stamp = time.strftime('%m%d-%H%M')
    if kaggle_account and kaggle_account != 'local':
        return f'{tag}-{kaggle_account}-{stamp}'
    return f'{tag}-S{seed}-{stamp}'



def count_trainable_params(agent: Any) -> int:
    seen: set[int] = set()
    total = 0
    for attr in ('actor', 'critic', 'actors', 'critics'):
        mod = getattr(agent, attr, None)
        if mod is None:
            continue
        for m in (mod if isinstance(mod, (list, tuple)) else [mod]):
            if hasattr(m, 'parameters'):
                for p in m.parameters():
                    if getattr(p, 'requires_grad', True) and id(p) not in seen:
                        seen.add(id(p))
                        total += int(p.numel())
    for attr in ('log_alpha', 'log_alpha_c', 'log_alpha_d'):
        t = getattr(agent, attr, None)
        if t is not None and hasattr(t, 'numel') and getattr(t, 'requires_grad', False) and id(t) not in seen:
            seen.add(id(t))
            total += int(t.numel())
    return total



def sample_gpu_vram_gb() -> dict[int, float]:
    out: dict[int, float] = {}
    try:
        res = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2.0, check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(',')]
                if len(parts) == 2 and parts[0].isdigit():
                    out[int(parts[0])] = round(float(parts[1]) / 1024.0, 2)
    except Exception:
        pass
    return out


class ThreeSectionWandb(SafeWandbDeliveryV420):
    """Optional remote visualization with persisted ID and step offsets.

    A run is never initialized unless caller passes explicit opt-in. Training
    can stream live; the finished eval/test process resumes SAME run ID.
    """
    def __init__(self,run_dir:Path,*,project:str,entity:str|None,
                 algo:str,seed:int,name:str|None=None,mode:str='online',
                 training_resume_step:int|None=None,wandb_module:Any=None,config:dict|None=None):
        if not project or algo not in ('matd3','masac','maddpg','mappo','facmac') or isinstance(seed,bool) or not isinstance(seed,int) or seed<0:
            raise ValueError('W&B V419 3-sections requires project/MATD3-MASAC-MADDPG-MAPPO-FACMAC/non-negative int seed')
        if mode not in ('online','offline'):
            raise ValueError('Invalid W&B mode')
        self.run_dir=Path(run_dir)
        self.run_dir.mkdir(parents=True,exist_ok=True)
        self.path=self.run_dir/'wandb_three_sections_run.json'
        acct=resolve_kaggle_account(config)
        horizon=(config or {}).get('horizon') or 200
        if self.path.exists():
            data=json.loads(self.path.read_text(encoding='utf8'))
            for k,v in dict(schema=SCHEMA,project=project,entity=entity,
                            algo=algo,seed=seed).items():
                if data.get(k)!=v:raise ValueError('W&B run contract mismatch: '+k)
            if acct!='local' or 'kaggle_account' not in data:data['kaggle_account']=acct
        else:
            data=dict(schema=SCHEMA,project=project,entity=entity,algo=algo,seed=seed,
                      run_id=uuid4().hex[:8],
                      horizon=int(horizon),run_name=name or default_wandb_run_name(algo,seed,acct,horizon),
                      kaggle_account=acct,
                      last_training_step=-1,last_evaluation_step=-1,
                      test_published=False,previous_runs=[])
            _atomic_json(self.path,data)
        self.data=data
        envs=(config or {}).get('num_envs',data.get('train_envs',1024))
        if type(envs) is not int or envs<1:raise ValueError('Invalid training environment count')
        if 'train_envs' in data and data['train_envs']!=envs:raise ValueError('W&B training env count changed')
        data['train_envs']=envs
        if (config or {}).get('num_param') is not None:data['num_param']=int(config['num_param'])
        if data.get('delivery_pending', False):
            # SDK acceptance is not durable delivery. A failed finish or crash
            # must replay retained scalars, without an old SDK step suppressing them.
            data['previous_runs'].append(dict(run_id=data['run_id'],
                reason='delivery_uncertain_replayed_local_scalars'))
            data.update(run_id=uuid4().hex[:8], last_training_step=-1,
                        last_evaluation_step=-1, test_published=False)
        if training_resume_step is not None and self.data['last_training_step']>training_resume_step:
            # Rolling full-session replay discards metrics after checkpoint.
            # Never mix stale remote values from a discarded trajectory.
            self.data['previous_runs'].append(dict(run_id=self.data['run_id'],
                discarded_after_step=training_resume_step))
            self.data['run_id']=uuid4().hex[:8]
            self.data['last_training_step']=-1
            self.data['last_evaluation_step']=-1
            self.data['test_published']=False
            _atomic_json(self.path,self.data)
        if wandb_module is None:
            import wandb
            wandb_module=wandb
        self.wandb=wandb_module
        self.run=None
        self.replayed_training_points=0;self.replayed_evaluation_points=0
        self.data['delivery_pending']=True
        _atomic_json(self.path,self.data)
        try:
            _wb_base=dict(base_url=os.environ.get('WANDB_BASE_URL','https://api.wandb.ai'),
                console='off',disable_code=True,disable_git=True,
                disable_job_creation=True,init_timeout=20,finish_timeout=20)
            _wb_extras=dict(x_save_requirements=False,x_disable_meta=True,
                x_disable_stats=True,x_disable_machine_info=True,
                ignore_globs=('*.pt','*.ckpt','*.jsonl','*.zst'))
            try:_wb_settings=wandb_module.Settings(**_wb_base,**_wb_extras)
            except Exception:_wb_settings=wandb_module.Settings(**_wb_base)
            self.run=wandb_module.init(project=project,entity=entity,
                  id=self.data['run_id'],name=self.data['run_name'],
                  resume='allow',mode=mode,job_type='three_sections_diagnostics',
                  config={'algo':algo,'seed':seed,'kaggle_account':self.data['kaggle_account'],**({'num_param':int(self.data['num_param'])} if self.data.get('num_param') is not None else {}),**(config or {})},
                  save_code=False,settings=_wb_settings)
            self.run.define_metric('training_episodes',hidden=True)
            self.run.define_metric('env_step',hidden=True)
            for sec,x in (('Training','Training/vector_step'),
                          ('Evaluation','Evaluation/vector_step'),
                          ('Test','Test/best_actor_step')):
                self.run.define_metric(x,hidden=True)
            self.run.define_metric('Training/*',step_metric='env_step',step_sync=False,summary='none')
            self.run.define_metric('Evaluation/*',step_metric='env_step',step_sync=False,summary='none')
            for tk in ONLINE_TEST_KEYS:
                self.run.define_metric('Test/'+tk,step_metric='env_step',step_sync=False,summary='last')
            self._sync_run_summary()
        except Exception as error:
            self.delivery_error('init',error)
            self.run=None
        if training_resume_step is not None:self.prune_spool(training_resume_step)
        self.replay_spool(training_resume_step)

    def set_num_param(self,num_param:int):
        n=int(num_param)
        self.data['num_param']=n
        if self.run is not None:
            try:
                if hasattr(self.run,'config') and hasattr(self.run.config,'update'):
                    self.run.config.update({'num_param':n},allow_val_change=True)
            except Exception:
                pass

        _atomic_json(self.path,self.data)

    def _sync_run_summary(self):
        vram=sample_gpu_vram_gb()
        for idx,key in ((0,'max_gpu0_vram_gb'),(1,'max_gpu1_vram_gb')):
            prev=float(self.data.get(key,0.0) or 0.0)
            cur=float(vram.get(idx,0.0))
            self.data[key]=round(max(prev,cur),2)
        if self.run is not None and hasattr(self.run,'config') and hasattr(self.run.config,'update'):
            try:
                payload={'kaggle_account':self.data.get('kaggle_account','local'),
                         'max_gpu0_vram_gb':float(self.data.get('max_gpu0_vram_gb',0.0) or 0.0),
                         'max_gpu1_vram_gb':float(self.data.get('max_gpu1_vram_gb',0.0) or 0.0)}
                if self.data.get('num_param') is not None:payload['num_param']=int(self.data['num_param'])
                if self.data.get('completed_episodes') is not None:
                    payload['completed_episodes']=int(self.data['completed_episodes'])
                self.run.config.update(payload,allow_val_change=True)
            except Exception:
                pass

    def emit_training(self,point:dict,*,spool=True):
        step=int(point['Training/vector_step'])
        if step<=self.data['last_training_step']:
            return False
        if set(point)-({'Training/vector_step'}|{'Training/'+k for k in
             [*TRAIN_KEYS.values(),'critic_loss','actor_loss','step_reward_mean',
              'throughput_transitions_per_s','optimizer_updates','completed_episodes_total',
              'completed_episodes_window','matured_cohort_episodes',
              'matured_offered_packets','matured_received_packets',
              'pending_packets_at_cutoff','invalid_cohort_episodes','ack_failures','packet_drops','avg_hops','radio_energy_j','mean_aoi_s','goodput_kbps',*TRAIN_DIAGNOSTICS,*DERIVED_NET_KEYS]}):
            raise ValueError('Unexpected W&B training keys')
        compact=filter_essential_wandb_payload(point)
        ready=self.retry_failed_delivery() if spool else True
        if spool:self.spool_scalars(compact)
        if not ready:return False
        if step<=self.data['last_training_step']:return True
        if not self.safe_log(online_history(compact)):return False
        self.data['last_training_step']=step
        if point.get('Training/completed_episodes_total') is not None:
            prev_ep=int(self.data.get('completed_episodes') or 0)
            self.data['completed_episodes']=max(prev_ep,int(point['Training/completed_episodes_total']))
        self._sync_run_summary()
        _atomic_json(self.path,self.data)
        return True

    def emit_evaluation(self,points:list[dict],*,spool=True):
        n=0
        for point in points:
            step=int(point['Evaluation/vector_step'])
            if step<=self.data['last_evaluation_step']:continue
            compact=filter_essential_wandb_payload(point)
            ready=self.retry_failed_delivery() if spool else True
            if spool:self.spool_scalars(compact)
            if not ready:continue
            if step<=self.data['last_evaluation_step']:
                n+=1;continue
            if not self.safe_log(online_history(compact)):continue
            self.data['last_evaluation_step']=step
            self._sync_run_summary()
            _atomic_json(self.path,self.data)
            n+=1
        return n

    def emit_test(self,point:dict,*,spool=True):
        if self.data['test_published']:
            return False
        if any(not k.startswith('Test/') for k in point):
            raise ValueError('Forbidden non-Test W&B history key')
        compact=filter_essential_wandb_payload(point)
        self._pending_test_v421=dict(compact)
        ready=self.retry_failed_delivery() if spool else True
        if spool:self.spool_scalars(compact)
        if not ready:return False
        if self.data['test_published']:return True
        log_pt={k:v for k,v in online_history(compact).items() if isinstance(v,(float,int))}
        if not self.safe_log(log_pt):return False
        if hasattr(self.run,'config') and hasattr(self.run.config,'update'):
            try:
                cfg={'best_actor_step':int(point['Test/best_actor_step'])}
                if point.get('Test/heldout_episodes') is not None:cfg['heldout_episodes']=int(point['Test/heldout_episodes'])
                self.run.config.update(cfg,allow_val_change=True)
            except Exception:
                pass
        self.data['test_published']=True
        self._pending_test_v421=None
        self._sync_run_summary()
        _atomic_json(self.path,self.data)
        return True
