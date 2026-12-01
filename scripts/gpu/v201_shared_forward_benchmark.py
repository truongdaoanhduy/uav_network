"""GPU benchmark: shared actor V192 6 launches vs V201 single B*N forward; not training."""
from pathlib import Path
import argparse,json,time,statistics,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    import torch
    from uav_network.algorithms.configuration.loader import load_learner_config
    from scripts.gpu.v192_shared_actor import SharedActorMATD3,SharedActorMASAC
    from scripts.gpu.v200_shared_bmm_vanilla import SharedActorBMMVanillaMATD3,SharedActorBMMVanillaMASAC
    cfg=load_learner_config(ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(35)
    obs=torch.randn(1024,6,553,device='cuda:0')*.1;obs[:,:,9]=1.
    rows=[]
    for name,reference,fast in [('matd3',SharedActorMATD3,SharedActorBMMVanillaMATD3),
                                  ('masac',SharedActorMASAC,SharedActorBMMVanillaMASAC)]:
        models=[reference(cfg,553,3318,'cuda:0'),fast(cfg,553,3318,'cuda:0')]
        models[1].actors[0].load_state_dict(models[0].actors[0].state_dict())
        ra=models[0].act_batch(obs,deterministic=True,return_tensors=True).continuous
        rb=models[1].act_batch(obs,deterministic=True,return_tensors=True).continuous
        diff=(ra-rb).abs().max().item()
        for label,model in [('old_v192',models[0]),('v201_batched',models[1])]:
            v=[]
            for k in range(45):
                torch.cuda.synchronize();tic=time.perf_counter()
                model.act_batch(obs,deterministic=True,return_tensors=True)
                torch.cuda.synchronize()
                if k>=5:v.append((time.perf_counter()-tic)*1000)
            rows.append({'algo':name,'variant':label,'median_ms':round(statistics.median(v),5),
                         'max_deterministic_action_diff':diff})
        del models
    result={'device':torch.cuda.get_device_name(),'size':'[1024,6,553]','scope':'inference only',
            'rows':rows}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
