#!/usr/bin/env python3
"""Controlled paired MATD3 head-init experiment, returns reproducible JSON.

Only compare same scenario/seed/update budget; summary stats are not a
multi-seed conclusion or proof of convergence. A/B changes Actor XY and Q heads.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path

def compare(baseline:dict,trial:dict)->dict:
    constraints=('world_params','algorithm','seed','steps','world_steps','envs',
                 'learning_starts','batch_size','learner_hyperparameters','shield_mode',
                 'actor_observation_dim','actor_architecture')
    for key in constraints:
        if baseline.get(key)!=trial.get(key):
            raise ValueError(f'A/B mismatch in {key}: {baseline.get(key)!r} vs {trial.get(key)!r}')
    if baseline.get('ddpg_small_head_v294') or not trial.get('ddpg_small_head_v294'):
        raise ValueError('Expected V293 baseline vs explicit V294 small-head trial')
    if baseline.get('updates')!=trial.get('updates'):
        raise ValueError('Different MATD3 learner-update counts')
    if baseline.get('heldout_evaluation',{}).get('completed_episodes')!=trial.get('heldout_evaluation',{}).get('completed_episodes'):
        raise ValueError('Mismatched heldout episode count')
    if baseline.get('integration_pass') is not True or trial.get('integration_pass') is not True:
        raise ValueError('A/B includes nonintegrating run')
    def measure(j):
        m=j['heldout_evaluation']['metrics']
        updates=[v for v in j['final_record']['updates'] if 'motion_saturation_fraction' in v]
        if not updates:
            raise ValueError('No actor-update diagnostic; cannot quantify tanh saturation')
        s=updates[-1]
        counts=j['zhang_penalty_event_counts'];slots=j['world_steps']*j['envs']*6
        return {
          'world_steps':j['world_steps'],'learner_updates':j['updates'],
          'completed_train_episodes':j.get('episodes_ended_total'),
          'actor_pre_tanh_abs_mean_last':s['motion_pre_tanh_abs_mean'],
          'actor_tanh_abs_gt_099_percent_last':s['motion_saturation_fraction']*100,
          'heldout_return_mean':m['return']['mean'],
          'heldout_episode_length_mean':m['length']['mean'],
          'heldout_coverage_percent_mean':m['team_coverage_pct']['mean'],
          'heldout_gcs_delivery_percent_mean':m['gcs_delivery_pct']['mean'],
          'heldout_full15_success_mean':m['full15_success']['mean'],
          'training_oob_fraction_of_scheduled_uav_steps':counts['outside_AoI']/slots,
          'training_building_fraction_of_scheduled_uav_steps':counts['building_entry']/slots,
          'training_pair_violation_units_per_scheduled_uav_step':counts['pair_agent_violations']/slots,
        }
    b=measure(baseline);v=measure(trial)
    return {'comparison':'V293 PyTorch default vs V294 DDPG ICLR16 small output heads',
            'same_seed':baseline['seed'],'matched_envs':baseline['envs'],
            'reward_and_scene_match':True,'same_learner_configuration':True,
            'changed_parameters':'Actor XY and twin critics final-layer initialization only, comm logits unchanged',
            'V293':b,'V294':v,
            'V294_minus_V293':{k:v[k]-b[k] for k in b if isinstance(b[k],(int,float)) and k not in ('world_steps','learner_updates')},
            'cautions':['One train seed; heldout sample is not a confidence interval',
                        'Two initialization groups (actor XY and critic heads) changed together',
                        'Lower tanh saturation does not imply better coverage or return',
                        'Saturation can reappear after more optimization steps',
                        'Extra torch random draws during V294 head init mean equal seeds do NOT imply identical later noise streams']}

def main()->int:
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    data=compare(json.loads(a.baseline.read_text()),json.loads(a.trial.read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(data,indent=2,ensure_ascii=False))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
