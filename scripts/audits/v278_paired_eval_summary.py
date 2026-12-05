"""Compare matched-seed heldout rollout records for V278 pilots (exploratory)."""
import argparse,json
from pathlib import Path
import numpy as np

METRICS=('gcs_delivery_pct','team_coverage_pct','gcs_delivered_coverage_pct','return','battery_pct','false_confirmed_cells','safety_failed','full40_success')


def compare(full,lean,seed=20261206):
    f=full['heldout_evaluation'];l=lean['heldout_evaluation']
    assert f['eval_seed']==l['eval_seed']
    assert f['eval_episodes_requested']==l['eval_episodes_requested']
    # When all episodes have equal horizon and finish simultaneously, the
    # tracker preserves input-world order; otherwise don't assume ID parity.
    ft=f['episode_records']['length'];lt=l['episode_records']['length']
    assert len(ft)==len(lt) and len(set(ft))==len(set(lt))==1 and ft[0]==lt[0], 'Cannot pair episodes with different finish lengths'
    rng=np.random.default_rng(seed);res={}
    for key in METRICS:
        a=np.asarray(f['episode_records'][key],dtype=np.float64)
        b=np.asarray(l['episode_records'][key],dtype=np.float64)
        assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        d=b-a
        boots=np.mean(d[rng.integers(len(d),size=(20000,len(d)))],axis=1)
        res[key]={'n':int(len(d)),'full553_mean':float(a.mean()),'lean353_mean':float(b.mean()),
                  'lean_minus_full_mean':float(d.mean()),'boot95_paired_difference':[float(v) for v in np.quantile(boots,[.025,.975])],
                  'lean_higher_count':int((d>1e-5).sum()),'full_higher_count':int((d<-1e-5).sum()),'tie_count':int((np.abs(d)<=1e-5).sum())}
    return {'algorithm':full.get('algorithm', 'unknown'),'eval_seed':f['eval_seed'],'training_seed':full.get('seed'),
            'source':'Exploratory matched 8 heldout worlds after only 353 learner updates; bootstrap describes evaluation-scene variability, NOT training-seed variability',
            'metrics':res}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--algorithm',choices=['masac','matd3'],required=True);p.add_argument('--train-seed',type=int,default=44);p.add_argument('--directory',type=Path,default=Path('docs/V278_EVIDENCE'));a=p.parse_args()
    f=json.loads((a.directory/f'v278_pilot_{a.algorithm}_full553_s{a.train_seed}.json').read_text())
    l=json.loads((a.directory/f'v278_pilot_{a.algorithm}_ds_lean353_s{a.train_seed}.json').read_text())
    out=compare(f,l);path=a.directory/f'V278_{a.algorithm.upper()}_S{a.train_seed}_PAIRED_EVAL_STATS.json';path.write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out['metrics'].items():print(k,'full',round(v['full553_mean'],3),'lean',round(v['lean353_mean'],3),'diff',round(v['lean_minus_full_mean'],3),'bootstrap95',list(map(lambda x:round(x,3),v['boot95_paired_difference'])),'wins',v['lean_higher_count'],v['full_higher_count'],v['tie_count'])
