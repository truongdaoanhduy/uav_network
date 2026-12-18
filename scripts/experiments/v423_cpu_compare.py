#!/usr/bin/env python3
"""Paired CPU-only V423 diagnostic: two algorithms x two MAC rules x two norms."""
from __future__ import annotations
import argparse
from dataclasses import dataclass,asdict,replace
import gc,hashlib,json,os,random,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src"),str(ROOT/"baselines/matd3_masac/src")]


@dataclass(frozen=True)
class CPUConfig:
    schema: str="V423_CPU_DIAGNOSTIC_1"
    seed: int=44
    num_envs: int=4
    batch_size: int=32
    replay_capacity: int=4096
    outer_steps: int=1000
    horizon: int=1000
    eval_episodes: int=8
    eval_seed: int=1000000044
    pre_tanh_reg: float=0.
    utd: int=4
    tau: float=.01
    log_interval: int=100

    def __post_init__(self):
        for k in ("num_envs","batch_size","replay_capacity","outer_steps","horizon",
                  "eval_episodes","log_interval"):
            if type(getattr(self,k)) is not int or getattr(self,k)<1:
                raise ValueError(k+" must be a positive integer")
        if self.schema!="V423_CPU_DIAGNOSTIC_1" or self.seed!=44 or self.eval_seed!=1000000044:
            raise ValueError("Unknown CPU diagnostic identity")
        if self.pre_tanh_reg!=0 or self.utd!=4 or self.tau!=.01:
            raise ValueError("Keep selected zero pre-Tanh/UTD4/tau0.01")
        if self.batch_size>self.replay_capacity:
            raise ValueError("Batch exceeds replay")
        if self.eval_episodes>100 or self.num_envs>32:
            raise ValueError("CPU diagnostics must be explicit reduced runs")

    @classmethod
    def load(cls,path):
        import yaml
        data=yaml.safe_load(Path(path).read_text())
        if not isinstance(data,dict) or set(data)!=set(asdict(cls())):
            raise ValueError("CPU YAML requires every declared field, without unknown fields")
        return cls(**data)


def atomic(path,data):
    from baselines_clean.v419_actor_bank import _atomic_json
    _atomic_json(Path(path),data)


def digest_linear(model):
    import torch
    h=hashlib.sha256()
    for name,layer in model.named_modules():
        if isinstance(layer,torch.nn.Linear):
            for p in (layer.weight,layer.bias):h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def make_env(cfg,size,seed):
    import torch
    from baselines_clean.training_runtime_v421 import make_training_env_v421
    return make_training_env_v421(use_warp=True,num_envs=size,obs_dim=91,cont_dim=5,
        disc_dim=8,horizon=cfg.horizon,device=torch.device("cpu"),seed=seed,
        reward_mode="auto",strict_host_checks=False,contact_rule="v421_closed")


def run_cell(cfg,folder,algo,norm,network):
    import numpy as np
    import torch
    from baselines_clean.models_v423 import build_model_v423
    from baselines_clean.runtime_v423 import activate_fixed_mac_v423,close_world_v423
    from baselines_clean.unified_e2e_agents_v414 import build_replay_buffer,sample_uniform_warmup_actions
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32,_baseline_source_digest
    from baselines_clean.transition_validation_v415 import validate_training_transition
    from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
    from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
    from scripts.eval_pool4000.probe_precision_v421 import PreciseEnergyEvalProbeV421
    if algo not in ("matd3","masac") or norm not in ("none","batchnorm") or network not in ("v421","v422"):
        raise ValueError("Unknown comparison cell")
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);configure_strict_fp32()
    import warp
    runtime=dict(python=sys.version,executable=sys.executable,torch=torch.__version__,
                 warp=warp.__version__,numpy=np.__version__,torch_threads=torch.get_num_threads())
    start_digest=_baseline_source_digest()
    script_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed)
    env=make_env(cfg,cfg.num_envs,cfg.seed)
    original_launch=env.world._launch
    if network=="v422":activate_fixed_mac_v423(env)
    obs=env.reset(seed=cfg.seed)
    # Environment construction cannot consume the policy's controlled initialization RNG.
    torch.manual_seed(cfg.seed)
    model=build_model_v423(algo,hidden_norm=norm,num_agents=6,obs_dim=91,cont_dim=5,
                          disc_dim=8,hidden_dims=(256,256),device="cpu")
    identity=dict(initial_observation_sha256=hashlib.sha256(obs.numpy().tobytes()).hexdigest(),
                  initial_actor_linear_sha256=digest_linear(model.actor),
                  initial_critic_linear_sha256=digest_linear(model.critic))
    replay=build_replay_buffer(num_envs=cfg.num_envs,
        steps_per_env=max(2,(cfg.replay_capacity+cfg.num_envs-1)//cfg.num_envs),
        num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,device=torch.device("cpu"),
        boundary_capacity=0)
    updates=0;last={};started=time.monotonic();completed=0
    try:
        for step in range(1,cfg.outer_steps+1):
            if step<=4:c,d=sample_uniform_warmup_actions(obs,model.adapter,8,xy_geometry="radial_disk")
            else:c,d=model.act(obs,explore=True)
            nxt,reward,term,trunc,done,info=env.step(c,d,auto_reset=True)
            validate_training_transition(obs,c,nxt,reward,info)
            if info["overflow"].any():raise RuntimeError("Training MAC overflow")
            replay.add_step(obs=obs,act_cont=c,act_disc=d,reward=reward,next_obs=nxt,
                            terminated=term,truncated=trunc)
            obs=info["reset_obs"];completed+=int(done.sum())
            if step>4 and len(replay)>=cfg.batch_size:
                for _ in range(cfg.utd):
                    values=model.update(replay.sample(cfg.batch_size));updates+=1
                    last={k:float(v) for k,v in values.items()}
                    if any(not np.isfinite(v) for v in last.values()):
                        raise RuntimeError("Nonfinite learner diagnostics")
            if step%cfg.log_interval==0 or step==cfg.outer_steps:
                print(json.dumps(dict(step=step,updates=updates,elapsed_s=time.monotonic()-started,
                                      completed_episodes=completed)),flush=True)
        model.save(folder/"learner.pt")
    finally:
        close_world_v423(env,original_launch)
    del replay,env;gc.collect()
    model.eval()
    env=make_env(cfg,cfg.eval_episodes,cfg.eval_seed)
    original_launch=env.world._launch
    reference=make_env(cfg,1,cfg.eval_seed);reference_launch=reference.world._launch
    probe=None
    try:
        seeds=[cfg.eval_seed+i for i in range(cfg.eval_episodes)]
        cases=prepare_independent_seed_bank(env,reference,seeds)
        if network=="v422":activate_fixed_mac_v423(env)
        probe=PreciseEnergyEvalProbeV421(env)
        with torch.inference_mode():
            oracle=evaluate_vectorized(model,env,horizon=cfg.horizon,seed=cfg.eval_seed,
                                       eval_tail_silent_steps=0)
        if oracle["eval_overflow"]!=0:raise RuntimeError("Validation MAC overflow")
        metrics=probe.result()
    finally:
        if probe is not None:probe.close()
        close_world_v423(env,original_launch)
        close_world_v423(reference,reference_launch)
    if (_baseline_source_digest()!=start_digest or
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=script_digest):
        raise RuntimeError("CPU diagnostic source changed during the cell")
    result=dict(status="COMPLETE",schema=cfg.schema,config=asdict(cfg),algo=algo,norm=norm,
        network=network,model_config=asdict(model.cfg),identity=identity,case_identity=cases,
        oracle=oracle,metrics=metrics,updates=updates,completed_training_episodes=completed,
        elapsed_s=time.monotonic()-started,last_diagnostics=last,
        source_digest=start_digest,script_sha256=script_digest,runtime=runtime,
        reduced_cpu_diagnostic=True,test1000_performed=False,convergence_claim=False,
        inference_protocol="native_cpu_batch_with_frozen_BN_statistics")
    atomic(folder/"RESULT.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/"configs/diagnostics/v423_cpu_comparison.yaml")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--outer-steps",type=int)
    p.add_argument("--algo",choices=("matd3","masac"))
    p.add_argument("--norm",choices=("none","batchnorm"))
    p.add_argument("--network",choices=("v421","v422"))
    args=p.parse_args(argv);cfg=CPUConfig.load(args.config)
    if args.outer_steps is not None:cfg=replace(cfg,outer_steps=args.outer_steps)
    from scripts.maintenance.verify_scenario_lock_v423 import check
    if check(ROOT):raise ValueError("V423 runtime lock failed")
    single=(args.algo is not None or args.norm is not None or args.network is not None)
    if single:
        if not(args.algo and args.norm and args.network):p.error("A cell needs algo/norm/network")
        run_cell(cfg,args.output,args.algo,args.norm,args.network);return 0
    args.output.mkdir(parents=True,exist_ok=False)
    import yaml
    frozen=args.output/"RUN_CONFIG.yaml";frozen.write_text(yaml.safe_dump(asdict(cfg),sort_keys=False))
    checksum=hashlib.sha256(frozen.read_bytes()).hexdigest()
    atomic(args.output/"PROTOCOL.json",dict(config=asdict(cfg),config_sha256=checksum,
           purpose="CPU factorial comparison, zero pre-Tanh, unchanged reward/XY",
           full_production_eval4000=False,test1000_performed=False))
    rows=[]
    for algo in ("matd3","masac"):
        for network in ("v421","v422"):
            for norm in ("none","batchnorm"):
                if hashlib.sha256(frozen.read_bytes()).hexdigest()!=checksum:
                    raise RuntimeError("Comparison config changed")
                name=algo+"_"+network+"_"+norm;print("START "+name,flush=True)
                cmd=[sys.executable,str(Path(__file__).resolve()),"--config",str(frozen),
                     "--output",str(args.output/name),"--algo",algo,"--norm",norm,"--network",network]
                with (args.output/(name+".log")).open("w") as stream:
                    code=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT).returncode
                if code:
                    atomic(args.output/"STATUS.json",dict(status="FAILED",cell=name,exit_code=code))
                    raise RuntimeError("CPU comparison failed; inspect "+name+".log")
                row=json.loads((args.output/name/"RESULT.json").read_text())
                if row["config"]!=asdict(cfg):raise RuntimeError("Child budget/config mismatch")
                for previous in rows:
                    for key in ("source_digest","script_sha256","runtime"):
                        if row.get(key)!=previous.get(key) or key not in row:
                            raise RuntimeError("Comparison source/runtime provenance changed: "+key)
                    if row["case_identity"]!=previous["case_identity"]:
                        raise RuntimeError("Unpaired validation cases")
                    if row["algo"]==previous["algo"] and row["identity"]!=previous["identity"]:
                        raise RuntimeError("Unpaired model/observation initialization")
                rows.append(row);atomic(args.output/"RESULTS.json",dict(results=rows))
                print("DONE "+name,flush=True)
    atomic(args.output/"STATUS.json",dict(status="COMPLETE",cells=len(rows),paired=True,
           reduced_cpu_diagnostic=True,test1000_performed=False,convergence_claim=False))
    return 0


if __name__=="__main__":raise SystemExit(main())
