"""8-step real Warp Neighbor82 CPU training vs 4-step + exact checkpoint + 4-step resume.

Checks full learner, optimizer, replay and world array end state; no CUDA claims.
Runs four algorithms SEQUENTIALLY with the same seed/small env budget.
"""
from __future__ import annotations
import json,subprocess,sys,tempfile,torch
from pathlib import Path

ROOT=Path.cwd();EVID=ROOT/'audit/v395_four_algo/evidence';EVID.mkdir(parents=True,exist_ok=True)
COMMON=[sys.executable,'baselines_clean/unified_e2e_train_eval_2xt4.py',
 '--use-warp-world','--mode','single_gpu','--device','cpu','--num-envs','2',
 '--replay-steps-per-env','20','--batch-size','4','--utd','1',
 '--warmup-outer-steps','2','--horizon','12','--eval-envs','0',
 '--eval-interval','0','--log-interval','40','--seed','44',
 '--save-full-checkpoint']
ALGOS=('matd3','masac','fast_matd3_simbav2','flash_masac_dist')


def compare(a,b,label):
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a)==set(b),(label,'keys')
        for k in a:compare(a[k],b[k],label+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),(label,'length')
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,label+'/'+str(i))
    elif isinstance(a,torch.Tensor):
        assert torch.equal(a,b),(label,'tensor',tuple(a.shape))
    elif a is None or isinstance(a,(int,float,str,bool)):
        assert a==b,(label,a,b)
    else:
        # NumPy RNG and values nested in source config: use numpy exact array check.
        import numpy as np
        if isinstance(a,np.ndarray):
            assert np.array_equal(a,b),(label,'ndarray')
        else:
            assert a==b,(label,'object',type(a))


def compare_live_replay(a,b,label):
    for k in ('schema','dims','t_ptr','total_steps'):
        compare(a[k],b[k],label+'/'+k)
    assert a['total_steps']==b['total_steps']==8
    stored=min(a['total_steps'],a['dims'][1])
    x,y=a['tensors'],b['tensors']
    assert set(x)==set(y)
    # torch.empty reserved but not-yet-written rows are arbitrary bytes and
    # deliberately excluded: compare only allocated *meaningful* transitions.
    ring_keys={'obs','act_cont','act_disc','reward','terminated','truncated',
               'boundary_id','privileged'}
    for k in x:
        if k in ring_keys:
            compare(x[k][:stored],y[k][:stored],label+'/LIVE/'+k)
        elif k in {'boundary_next_obs','boundary_next_priv'}:
            # Boundary slots are meaningful only if corresponding bid is live.
            used=a['tensors']['boundary_id'][:stored]
            ids=used[used>=0].to(torch.int64)
            slots=torch.unique(torch.remainder(ids,a['dims'][6]))
            if len(slots):compare(x[k][slots],y[k][slots],label+'/BOUNDARY/'+k)
        else:
            compare(x[k],y[k],label+'/FULL/'+k)


def run(algo,steps,output,resume=None):
    cmd=COMMON+['--algo',algo,'--outer-steps',str(steps),'--checkpoint-dir',str(output)]
    if resume:cmd+=['--resume-from',str(resume)]
    r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,check=False,timeout=100)
    fname=EVID/f'REAL_SPLIT_{algo}_{steps}_{"resume" if resume else "fresh"}_CPU.log'
    fname.write_text('COMMAND '+repr(cmd)+'\nEXIT '+str(r.returncode)+'\nSTDOUT\n'+r.stdout+'\nSTDERR\n'+r.stderr)
    assert r.returncode==0,(algo,steps,r.stderr[-1500:])
    tag=f'{algo}_seed44_E2_T20_cpu_full_session.pt'
    ckpt=output/tag
    assert ckpt.exists(),str(ckpt)
    return torch.load(ckpt,map_location='cpu',weights_only=False)


def main():
    summary={}
    with tempfile.TemporaryDirectory(prefix='v395-four-real-resume-') as td:
        base=Path(td)
        for algo in ALGOS:
            uninterrupted=run(algo,8,base/f'{algo}-uninterrupted')
            split4=run(algo,4,base/f'{algo}-split4')
            resume=run(algo,8,base/f'{algo}-split8',base/f'{algo}-split4'/f'{algo}_seed44_E2_T20_cpu_full_session.pt')
            for k in ('step','total_updates','seed','num_envs','replay_steps_per_env'):
                compare(uninterrupted[k],resume[k],f'{algo}/{k}')
            assert uninterrupted['step']==resume['step']==8
            assert uninterrupted['total_updates']==resume['total_updates']==6
            for key in ('agent_state','env_state','obs','rng_states'):
                compare(uninterrupted[key],resume[key],f'{algo}/{key}')
            compare_live_replay(uninterrupted['replay_state'],resume['replay_state'],f'{algo}/replay_state')
            summary[algo]={'status':'PASS','whole_steps':8,'half_steps':4,
                'update_steps':6,'compare_scope':['agent_state','replay_state','env_state','obs','rng_states'],
                'source_digest_guard_inherited_from_V395':True}
            print(algo,'REAL_NEIGHBOR82_FULL_SESSION_ALL_STATES_EXACT_MATCH',flush=True)
    (EVID/'REAL_FULL_SESSION_ALL_FOUR_BITEXACT_CPU_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('FOUR_ALGO_REAL_CPU_BITEXACT_RESUME_PASS',len(summary),flush=True)

if __name__=='__main__':main()
