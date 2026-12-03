#!/usr/bin/env python3
"""V243 exact MLP BN BN final LN/RMS/BN: paired Val100 with strict custom loader.

Never edits original source, never calls Test1000 or updates train weights.
Same 100 deterministic V157 seed-worlds for every finalnorm variant.
"""
import sys,json,time,hashlib,torch
from pathlib import Path
from torch import nn
ROOT=Path("/workspace/v229_audit/source")
BASE=Path("/workspace/v243_lastnorm")
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src"),str(BASE)]
from v243_actor import V243BNMLPActor
from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint
from scripts.gpu import v176_deferred_eval as E
from scripts.gpu.v206_actor_saturation_probe import evaluate as geometric
from scripts.gpu.p02_run_state import validation_rank

ORIGINAL_LOAD=ActorOnlyCheckpoint.load
MODES=("ln","rms","bn")
def experimental_load(cls,path,algorithm,device):
    p=Path(path)
    if p.parent.name!="actors" or not p.parent.parent.name.startswith("T1000_"):
        return ORIGINAL_LOAD(p,algorithm,device)
    kind=p.parent.parent.name[len("T1000_"):]
    if kind not in MODES or algorithm!="matd3":
        raise ValueError("Unexpected experimental actor")
    blob=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
    assert blob["format"]=="v87_canonical_continuous_matd3" and blob["sharing"]=="independent_6"
    assert blob["obs_dim"]==553 and blob["state_dim"]==3318
    assert blob.get("v211_observation_transform","raw")=="raw"
    assert blob["config"]["continuous_dim"]==2 and blob["config"]["world"]["num_uavs"]==6
    models=nn.ModuleList([V243BNMLPActor(kind) for _ in range(6)])
    models.load_state_dict(blob["actors"],strict=True)
    models=models.to(device).eval().requires_grad_(False)
    assert all(p.dtype==torch.float32 for p in models.parameters())
    return cls(actors=models,algorithm=algorithm,obs_dim=553,state_dim=3318,
               model_updates=blob.get("updates",0),checkpoint_path=p)
ActorOnlyCheckpoint.load=classmethod(experimental_load)

def ckpt(mode,step):
    p=BASE/f"T1000_{mode}"/"actors"/f"actor_step{step:08d}.pt"
    assert p.is_file(),str(p)
    return p

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for piece in iter(lambda:f.read(1<<20),b""):h.update(piece)
    return h.hexdigest()

def init_parity():
    states={name:torch.load(ckpt(name,0),map_location="cpu",weights_only=True)["actors"] for name in MODES}
    allcommon=set.intersection(*(set(x) for x in states.values()))
    assert len(allcommon)>40,len(allcommon)
    for key in allcommon:
        for name in MODES[1:]:
            assert torch.equal(states["ln"][key],states[name][key]),(key,name)
    return {"num_common_state_keys":len(allcommon),"initial_common_states_exact_match":True}

def main():
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    proof=init_parity()
    print("STEP0_EQUAL_STATE",proof,flush=True)
    rows=[]
    for name in MODES:
        for step in (0,1000):
            path=ckpt(name,step)
            start=time.perf_counter()
            result=E.evaluate_one(path=path,algorithm="matd3",seed=100044,episodes=100,
                                  world_device="cuda:0",learner_device="cuda:0")
            E.validate_eval_result(result,episodes=100,seed=100044,require_local_ds=True)
            geom=geometric(checkpoint=path,algorithm="matd3",worlds=64,seed=44)
            row={
              "name":name,"step":step,"sha256":sha(path),
              "return":result["metrics"]["return"]["mean"],
              "delivery_pct":result["metrics"]["gcs_delivery_pct"]["mean"],
              "coverage_pct":result["metrics"]["team_coverage_pct"]["mean"],
              "discovery_pct":result["metrics"]["local_target_discovery_pct"]["mean"],
              "success15":result["metrics"]["full15_success"]["mean"],
              "safety_failed":result["metrics"]["safety_failed"]["mean"],
              "sat99_pct_initial64":geom["action_abs_gt_099"]*100,
              "mean_abs_pre_tanh_initial64":geom["pretanh_abs_mean"],
              "tanh_derivative_initial64":geom["tanh_derivative_mean"],
              "elapsed_sec":time.perf_counter()-start,
              "evaluation":result}
            rows.append(row)
            print("VAL100",name,step,"RETURN",row["return"],"DELIVERY",row["delivery_pct"],
                  "COVERAGE",row["coverage_pct"],"SAT64",row["sat99_pct_initial64"],flush=True)
    rank=lambda row:(validation_rank(row["evaluation"]),-row["step"])
    winner_trained=max((x for x in rows if x["step"]==1000),key=rank)
    winner_all=max(rows,key=rank)
    compact=lambda x:{k:v for k,v in x.items() if k not in ("evaluation",)}
    summary={
      "title":"V243 MLP hidden BatchNorm x2, final normalization comparison",
      "commit":"17091b72c8908b33531d981f3edd65820c1a65fc",
      "train_seed":44,"validation_seed":100044,
      "training_episodes":256,"validation_episodes_per_checkpoint":100,
      "paired":True,"test1000_never_used":True,"fp32":True,
      "architecture":"Linear(553,256)-BN-ReLU-Linear(256,256)-BN-ReLU-FINAL{LN,RMS,BN}-Linear(256,2)-tanh; NO residual",
      "initial_parity":proof,
      "rows":rows,
      "best_trained_by_canonical_validation_rank":compact(winner_trained),
      "best_all_by_canonical_validation_rank":compact(winner_all)
    }
    (BASE/"PAIRED_VAL100_6CHECKPOINTS.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("BEST_TRAINED",compact(winner_trained),flush=True)
    print("BEST_ALL",compact(winner_all),flush=True)
    print("PAIRED_VAL100_DONE",flush=True)

if __name__=="__main__":main()
