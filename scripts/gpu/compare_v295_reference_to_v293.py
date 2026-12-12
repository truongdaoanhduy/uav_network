#!/usr/bin/env python3
"""Compare archived V293 hybrid to V295 reference, identifying confounders.

A/B has exactly equal world physics, rewards and TD3 hyperparameters but not
identical policy/MAC/warmup architectures. DO NOT claim causal one-factor result.
"""
import argparse,json
from pathlib import Path

def compare(control,trial):
    fixed=('world_params','scenario_sha256','algorithm','seed','envs','world_steps',
           'updates','batch_size','learning_starts','learner_hyperparameters',
           'actor_observation_dim','zhang_reward_no_shield','zhang_reward_align_v288',
           'shield_mode','replay_action_mode','replay_capacity_requested')
    for k in fixed:
        if control.get(k)!=trial.get(k):raise ValueError(f'Cannot compare mismatched {k}')
    for k in ('eval_seed','eval_episodes_requested','completed_episodes'):
        if control['heldout_evaluation'][k]!=trial['heldout_evaluation'][k]:
            raise ValueError(f'Cannot compare mismatched heldout.{k}')
    if control.get('matd3_reference_v295') or not trial.get('matd3_reference_v295'):
        raise ValueError('Control must be V293, trial must be V295')
    if not (control.get('learned_communication') and not trial.get('learned_communication')):
        raise ValueError('Only learned-MAC vs fixed-MAC comparison supported')
    if control.get('integration_pass') is not True or trial.get('integration_pass') is not True:
        raise ValueError('Missing integration PASS')
    def metrics(j):
        m=j['heldout_evaluation']['metrics'];c=j['zhang_penalty_event_counts'];n=j['envs']*j['world_steps']*6
        z=[a for a in j['final_record']['updates'] if 'motion_saturation_fraction' in a][-1]
        return {
            'actor_saturation_percent_end':z['motion_saturation_fraction']*100,
            'pre_tanh_abs_mean_end':z['motion_pre_tanh_abs_mean'],
            'heldout_return_mean':m['return']['mean'],
            'heldout_coverage_percent':m['team_coverage_pct']['mean'],
            'heldout_gcs_delivery_percent':m['gcs_delivery_pct']['mean'],
            'heldout_full_15_success_rate':m['full15_success']['mean'],
            'heldout_episode_length_mean':m['length']['mean'],
            'training_return_mean':j['completed_episodes_summary']['metrics']['return']['mean'] if j.get('episodes_ended_total',0) else None,
            'training_completed_episodes':j['episodes_ended_total'],
            'outside_AoI_uav_step_fraction':c['outside_AoI']/n,
            'building_occupancy_uav_step_fraction':c['building_entry']/n,
            'uav_pair_violation_units_per_uav_step':c['pair_agent_violations']/n,
            'outside_AoI_count':c['outside_AoI'],
            'building_occupancy_count':c['building_entry'],
            'uav_pair_violation_units':c['pair_agent_violations'],
        }
    base=metrics(control);new=metrics(trial)
    return {
      'comparison':'V293 learned hybrid MATD3 / hidden BN vs V295 continuous MATD3 / fixed MAC',
      'source_reference':'Ackermann MATD3 Alg1; BenchMARL Maddpg, Lowe MADDPG',
      'fixed_inputs_verified':list(fixed),
      'training_seed':control['seed'],
      'heldout_seed':trial['heldout_evaluation']['eval_seed'],
      'confounders':[
          'V293 learned masked Gumbel communication 3 logits; V295 fixed event-driven communication',
          'V293 hidden BatchNorm, V295 plain ReLU MLP',
          'V293 no random uniform warmup; V295 4096 true-transition warmup',
          'V293 no actor logits regularizer; V295 regularizer coefficient 0.001',
          'Actor 5 logits vs 2 logits and critic 600 vs 582 dimensions',
          'Same seed does not guarantee matching random streams between architectures',
          'One training seed only; no statistical confidence interval',
       ],
      'V293':base,'V295':new,
      'V295_minus_V293':{k:new[k]-base[k] for k in base
                          if isinstance(new[k],(float,int)) and isinstance(base[k],(float,int))},
      'no_claim_of_convergence_or_causal_isolation':True,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--control',type=Path,required=True)
    ap.add_argument('--trial',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    result=compare(json.loads(args.control.read_text()),json.loads(args.trial.read_text()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('COMPARISON_PASS',result['training_seed'],result['heldout_seed'],
          result['V295_minus_V293'])

if __name__=='__main__':main()
