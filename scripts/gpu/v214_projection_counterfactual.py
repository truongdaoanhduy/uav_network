#!/usr/bin/env python3
"""GPU paired counterfactual for structural unit-disk action aliasing.

Two independent Warp worlds share identical initial seed/config and discrete
comm actions. The sole intervention is a proposed continuous 2-D action
inside/outside disk. This is an *environment mapping* test, not proof the
learned critic has an incorrect direction or the cause of poor return.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"research/zhang_xue/src")]


def _world(seed: int = 44, worlds: int = 32):
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
    p=GPUWorldV80Params.from_yaml(
       ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml",
       envs=worlds,device="cuda:0",seed=seed)
    return WarpParallelMissionV80(p)


def _t(w, key):
    return wp.to_torch(w.buffers[key]).detach().clone()


def main():
    wp.init()
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():raise RuntimeError("REAL NVIDIA CUDA GPU required")
    results={}
    for name, pair in (
        ("same_radial_direction_outside_unit_disk",((.8,.8),(1.,1.))),
        ("different_radial_direction_inside_unit_disk",((.1,.1),(.2,.2))),
    ):
        w1,w2=_world(),_world()
        before_positions_diff=(_t(w1,"positions")-_t(w2,"positions")).abs().max().item()
        before_vel_diff=(_t(w1,"velocities")-_t(w2,"velocities")).abs().max().item()
        assert before_positions_diff==0 and before_vel_diff==0,"Worlds not identical initially"
        device=torch.device("cuda:0")
        a=torch.tensor(pair[0],device=device,dtype=torch.float32).reshape(1,1,2).expand(32,6,2).clone()
        b=torch.tensor(pair[1],device=device,dtype=torch.float32).reshape(1,1,2).expand(32,6,2).clone()
        comm=torch.zeros((32,6),device=device,dtype=torch.int32)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            w1.step(wp.from_torch(a,dtype=wp.float32),wp.from_torch(comm,dtype=wp.int32))
            w2.step(wp.from_torch(b,dtype=wp.float32),wp.from_torch(comm,dtype=wp.int32))
        diffs={}
        for k in ("candidates","v_safe","positions","velocities","reward"):
            x,y=_t(w1,k),_t(w2,k)
            diffs[k+"_max_abs_diff"]=float((x.float()-y.float()).abs().max().item())
            diffs[k+"_mean_abs_diff"]=float((x.float()-y.float()).abs().mean().item())
        result={"action_A":list(pair[0]),"action_B":list(pair[1]),
                "r_A":float(torch.linalg.vector_norm(a[0,0]).item()),
                "r_B":float(torch.linalg.vector_norm(b[0,0]).item()),
                "same_initial_position":before_positions_diff==0,
                "same_initial_velocity":before_vel_diff==0,
                "identical_actual_proposed_action":bool(torch.equal(a,b)),
                "comparisons":diffs}
        results[name]=result
    outer=results["same_radial_direction_outside_unit_disk"]["comparisons"]
    assert all(outer[k+"_max_abs_diff"]<1e-5 for k in ("candidates","v_safe","velocities","reward")),outer
    inner=results["different_radial_direction_inside_unit_disk"]["comparisons"]
    assert inner["candidates_max_abs_diff"]>0.1,inner
    summary={
      "scope":"One-step deterministic state-matched GPU experiment, not a trained-policy causal attribution",
      "seed":44,"worlds":32,"fp32":True,
      "scenario":"V157 frozen/unaltered",
      "results":results,"outside_pair_physically_aliased":True,
      "inside_pair_candidate_velocity_distinguishable":True
    }
    out=Path("/workspace/v214_evidence/V214_STRUCTURAL_PROJECTION_PAIRED_GPU.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(summary,indent=2)+"\n")
    print("GPU_PAIRED_PROJECTION_PASSED",json.dumps(summary),flush=True)


if __name__=="__main__":main()
