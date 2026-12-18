"""Trace one case with real FP32 kernels and padded Actor batches; diagnostic only."""
from pathlib import Path
import sys,os,json,time,gc
ROOT=Path('/root/uav-ee59-fp32-validation')
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/ee59-energy-trace-canonical')
OUT.mkdir(exist_ok=False)
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src')]
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import torch,warp as wp
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
from baselines_clean.unified_e2e_agents_v414 import build_agent
from baselines_clean.training_runtime_v421 import make_training_env_v421
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe
from baselines_clean.v419_actor_bank import read_bank
from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
configure_strict_fp32();torch.cuda.set_device(0)
bank_dir=OUT.parent/'ee59-cuda-validation/matd3_h1000/actor_bank'
bank=read_bank(bank_dir);snapshot=bank['snapshots'][1]
state=torch.load(bank_dir/snapshot['file'],map_location='cpu',weights_only=True)
seed=1000000044+93
original=json.loads((OUT.parent/'ee59-cuda-val100/matd3_batch100.json').read_text())
expected_map=original['case_map_sha256'][93]
rows=[]
for padding,index in [(100,93),(50,43)]:
    started=time.monotonic()
    kwargs=dict(use_warp=True,num_envs=1,obs_dim=91,cont_dim=5,disc_dim=8,horizon=1000,device=torch.device('cuda:0'),seed=seed,reward_mode='auto',strict_host_checks=False,contact_rule='v421_closed')
    env=make_training_env_v421(**kwargs);reference=make_training_env_v421(**kwargs)
    identity=prepare_independent_seed_bank(env,reference,[seed])
    assert identity['case_map_sha256']==[expected_map]
    del reference
    agent=build_agent(algo='matd3',share_param=bank['share_param'],num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,device=torch.device('cuda:0'),seed=44,num_envs=padding,xy_geometry=bank['xy_geometry'],tau=bank['tau'],pre_tanh_reg=float(bank.get('pre_tanh_reg',0)))
    agent.actor.load_state_dict(state['actor_state'],strict=True);agent.eval()
    from scripts.eval_pool4000.actors import install_batched_actors
    install_batched_actors(agent,[state['actor_state']]*40,100)
    actions=[];energies=[];physical=[];positions=[]
    class Padded:
        def act(self,obs,explore=False):
            value=torch.zeros((4000,*obs.shape[1:]),device=obs.device,dtype=obs.dtype)
            value[93].copy_(obs[0])
            cont,disc=agent.act(value,explore=explore)
            a=cont[93:94];d=None if disc is None else disc[93:94]
            actions.append(a.detach().clone())
            return a,d
    original_step=env.step
    def traced_step(*args,**kwargs):
        with env._warp_scope():
            b=env.world.buffers
            if not physical:
                physical.append(torch.stack([wp.to_torch(b['battery'])[0].clone(),wp.to_torch(b['battery_comp'])[0].clone()]))
        result=original_step(*args,**kwargs)
        info=result[-1]
        energies.append(torch.stack([info['energy_j'][0],info['battery_delta_j'][0],info['retirement_writeoff_j'][0]]).clone())
        with env._warp_scope():
            b=env.world.buffers
            positions.append(wp.to_torch(b['positions'])[0].clone())
        return result
    env.step=traced_step;probe=V419EvalProbe(env)
    try:
        evaluate_vectorized(Padded(),env,horizon=1000,seed=seed)
        record=probe.result()['episode_records'][0]
        with env._warp_scope():
            b=env.world.buffers
            physical.append(torch.stack([wp.to_torch(b['battery'])[0].clone(),wp.to_torch(b['battery_comp'])[0].clone()]))
        trace=dict(actions=torch.cat(actions),per_step_energy=torch.stack(energies),positions=torch.stack(positions),battery_endpoints=torch.stack(physical))
        torch.save({k:v.cpu() for k,v in trace.items()},OUT/f'pad{padding}.pt')
        e=trace['per_step_energy'].double().sum(0).cpu().tolist()
        bb=trace['battery_endpoints'].double()
        balance=(bb[:,0]-bb[:,1]).sum(-1)
        row=dict(padding=padding,case_row=index,seed=seed,map_sha256=expected_map,episode=record,info_sum_fp64=e,endpoint_balance_drop=float((balance[0]-balance[1]).cpu()),wall_s=time.monotonic()-started)
        rows.append(row)
        (OUT/f'pad{padding}.json').write_text(json.dumps(row,indent=2))
        print(json.dumps({k:v for k,v in row.items() if k!='episode'}),flush=True)
    finally:probe.close()
    del probe,env,agent;gc.collect();torch.cuda.empty_cache()
a=torch.load(OUT/'pad100.pt',weights_only=True);b=torch.load(OUT/'pad50.pt',weights_only=True)
result=dict(scope='Single independent case, env1 physics both sides; Both requested batches now use the existing production Actor40x100 and logical row93. This env1 experiment isolates the proposed inference fix; not a whole4000-world parity benchmark.',rows=rows,action_max=float((a['actions']-b['actions']).abs().max()),position_max=float((a['positions']-b['positions']).abs().max()),per_step_energy_max=float((a['per_step_energy']-b['per_step_energy']).abs().max()),endpoints_max=float((a['battery_endpoints']-b['battery_endpoints']).abs().max()))
(OUT/'SUMMARY.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
