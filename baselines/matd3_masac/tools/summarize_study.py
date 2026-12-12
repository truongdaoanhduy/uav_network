"""Read immutable run evidence; validate paired controls and create result tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

OFFLINE=['05_A0_TANH_RAW','06_A1_ACTOR_RELU_RAW','07_A2_BOTH_RELU_RAW',
         '08_A3_TANH_OBSNORM','09_A4_ACTOR_RELU_OBSNORM','10_A5_BOTH_RELU_OBSNORM',
         '11_A6_ACTOR_LAYERNORM','12_A7_REWARD_SCALE','13_A8_SOFT_LOGIT_L2']
AXES=['move_x','move_y','hello_power','data_power']


def read(p):
    return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();r=a.root.resolve();e=r/'evidence';offline=[];online=[];rows=[]
    for i,name in enumerate(OFFLINE):
        d=read(e/name/'RESULT.json');offline.append(d)
        assert d['final']['critic_updates']==1000 and d['final']['actor_updates']==500
        assert d['protocol']['base_seed']==44 and d['protocol']['device']=='cpu'
        cfg=d['protocol']['config'];m=d['final']['deterministic_mean']
        assert m['overall']['nonfinite']==0 and d['final']['nonfinite_parameters']==0
        rows.append(dict(case='A'+str(i),phase='offline',evidence=name,
            actor=cfg['actor_activation'],critic=cfg['critic_activation'],obsnorm=cfg['obs_normalization'],
            actor_ln=cfg['actor_layer_norm'],reward_scale=cfg['reward_scale'],logit_l2=cfg['logit_l2_weight'],
            sat99=m['overall']['sat99_pct'],exact_zero=m['overall']['zero_component_gradient_pct'],
            max_abs_z=m['overall']['max_abs_z'],mean_tanh_derivative=m['overall']['component_gradient_mean'],
            per_axis_sat99={k:v['sat99_pct'] for k,v in zip(AXES,m['per_axis'])}))
        name=f'{14+i}_WORLD_A{i}';d=read(e/name/'RESULT.json');online.append(d)
        assert d['critic_updates']==448 and d['actor_updates']==224
        assert d['protocol']['base_seed']==44 and d['protocol']['device']=='cpu'
        f=d['final_evaluation'];m=f['policy_diagnostics']['deterministic_mean']
        assert m['overall']['nonfinite']==0 and f['policy_diagnostics']['nonfinite_parameters']==0
        rows.append(dict(case='A'+str(i),phase='online',evidence=name,
            mean_return=f['mean_return'],coverage=f['mean_coverage'],
            initial_return=d['initial_evaluation']['mean_return'],
            initial_coverage=d['initial_evaluation']['mean_coverage'],
            length_by_env=f['length_by_env'],sat99=m['overall']['sat99_pct'],
            exact_zero=m['overall']['zero_component_gradient_pct'],max_abs_z=m['overall']['max_abs_z'],
            mean_tanh_derivative=m['overall']['component_gradient_mean'],
            per_axis_sat99={k:v['sat99_pct'] for k,v in zip(AXES,m['per_axis'])},
            train_probe_sat99=d['final_training_diagnostics']['deterministic_mean']['overall']['sat99_pct']))
    primary=[offline[i] for i in (0,1,2,3,4,5,7,8)]  # A6 adds LN parameters.
    identities={key:sorted({d['protocol'][key] for d in primary}) for key in
                ('dataset_sha256','schedule_sha256','init_actor_sha256','init_critic_sha256')}
    identities['world_warmup_sha256']=sorted({d['warmup_replay_sha256'] for d in online})
    identities['world_source_hash']=sorted({d['protocol']['world_source_hash'] for d in online})
    assert all(len(v)==1 for v in identities.values()),identities
    receipts=[]
    for f in sorted(e.glob('*_RECEIPT.json')):
        d=read(f);log=e/(d['name']+'.log')
        assert d['status']=='COMPLETED' and not d['timed_out']
        assert hashlib.sha256(log.read_bytes()).hexdigest()==d['log_sha256']
        assert hashlib.sha256(json.dumps(d['source_files'],sort_keys=True).encode()).hexdigest()==d['source_hash']
        expected=1 if d['name'] in ('02_ACTIVATION_SPLIT_RED','23_LEGACY_CHECKPOINT_RED') else 0
        assert d['exit_code']==expected,(d['name'],d['exit_code'])
        receipts.append({k:d[k] for k in ('name','exit_code','source_hash','log_sha256')})
    checkpoints=[]
    for f in sorted(e.glob('*/learner.pt')):
        checkpoints.append(dict(path=str(f),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    out=dict(base_seed=44,offline_cases=9,online_cases=9,rows=rows,paired_control_identities=identities,
             receipts=receipts,scope='One-seed short CPU prototype; no convergence/robustness or CUDA claim')
    (e/'SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
    (e/'CHECKPOINT_MANIFEST.json').write_text(json.dumps(checkpoints,indent=2)+'\n')
    for phase in ('offline','online'):
        current=[x for x in rows if x['phase']==phase]
        with (e/f'{phase.upper()}_RESULTS.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(current[0]));w.writeheader();w.writerows(current)
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
