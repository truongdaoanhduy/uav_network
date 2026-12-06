#!/usr/bin/env python3
"""V303 non-mutating Warp-CPU reviewer probe of active V298/V302 full-flow contracts.

Evidence only: confirms violations, does NOT fix code or certify CUDA.
Uses V302 committed test fixture to reproduce exact relay event transitions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]

import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from scripts.gpu.run_v298_uavnetsim_warp_matd3 import build_command

SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml'
TEST_FILE=ROOT/'tests/test_v302_relay_admission_ack.py'


def audit_geometry(envs:int=16,seed:int=44)->dict:
    p=GPUWorldV80Params.from_yaml(
        SCENARIO,envs=envs,device='cpu',seed=seed,
        zhang_force_action=True,zhang_reward_no_shield=True,
        emit_pooled_observation=False,
        cw_inclusive_upper=0,enable_strongest_capture=True,
    )
    world=WarpParallelMissionV80(p)
    buildings=world.build_wp.numpy().reshape(envs,p.num_buildings,-1)
    blackouts=world.blackout_wp.numpy().reshape(envs,p.num_blackouts,-1)
    truth=world.buffers['truth'].numpy()
    errors=world.buffers['geometry_error'].numpy()
    overlaps=0
    overlap_worlds=0
    target_in_building=0
    target_in_blackout=0
    for e in range(envs):
        n=0
        for bx,by,hx,minus_hy,*_ in buildings[e]:
            hy=-float(minus_hy)
            for cx,cy,rad in blackouts[e]:
                x=(int(cx)+.5)*50.
                y=(int(cy)+.5)*50.
                dx=max(abs(float(bx)-x)-float(hx),0.)
                dy=max(abs(float(by)-y)-hy,0.)
                if dx*dx+dy*dy<float(rad)*float(rad):
                    n+=1
        overlaps+=n
        overlap_worlds+=int(n>0)
        for c in np.nonzero(truth[e])[0]:
            x=(int(c)%20+.5)*50.;y=(int(c)//20+.5)*50.
            for bx,by,hx,minus_hy,*_ in buildings[e]:
                if abs(x-bx)<hx and abs(y-by)<-minus_hy:
                    target_in_building+=1
            for cx,cy,rad in blackouts[e]:
                if (x-(int(cx)+.5)*50.)**2+(y-(int(cy)+.5)*50.)**2<float(rad)**2:
                    target_in_blackout+=1
    return {
        'envs':envs,'seed':seed,'num_targets':p.num_targets,'num_buildings':p.num_buildings,
        'num_blackouts':p.num_blackouts,'failed_geometry_worlds':int(np.count_nonzero(errors)),
        'target_counts_per_world':truth.sum(axis=1).astype(int).tolist(),
        'building_blackout_intersections':overlaps,'worlds_with_building_blackout_overlap':overlap_worlds,
        'target_building_intersections':target_in_building,'target_blackout_occurrences':target_in_blackout,
        'note':'Counting geometric circle-rectangle intersections in realized reset worlds; not proof of invalid world if overlap is allowed.',
    }


def audit_ack_cases()->dict:
    spec=importlib.util.spec_from_file_location('v302_ack_fixture',TEST_FILE)
    if spec is None or spec.loader is None:raise RuntimeError('Missing committed V302 fixture')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cases={}
    for kind in ('full_queue','hops_exceeded','visited_loop','app_ttl_expired','normal'):
        net=m._fixture(2 if kind!='full_queue' else 1)
        s=net.data
        if kind=='full_queue':
            m._set(s,'q_used',(0,1,0),1)
            m._set(s,'q_order',(0,1,0),0)
            m._set(s,'q_count',(0,1),1)
        if kind=='hops_exceeded':m._set(s,'q_hops',(0,0,0),int(net.dims.max_hops))
        if kind=='visited_loop':m._set(s,'q_visited',(0,0,0),3)
        if kind=='app_ttl_expired':m._set(s,'q_expiry',(0,0,0),500)
        wp.launch(m._end_tx,dim=1,inputs=[net.state,net.dims],device='cpu')
        cases[kind]={
            'ack_scheduled':int(s['state'].numpy()[0,1])==int(m.ST_SIFS),
            'relay_queue_len':int(s['q_count'].numpy()[0,1]),
            'source_wait_ack':int(s['state'].numpy()[0,0])==int(m.ST_WAIT_ACK),
            'loop_counter':int(s['stats_loop'].numpy()[0]),
            'ttl_counter':int(s['stats_ttl'].numpy()[0]),
        }
    return cases


def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'docs/V303_FULLFLOW_REVIEW/probe_seed44_cpu.json')
    args=parser.parse_args()
    command=build_command(['--algorithm','matd3','--output','/tmp/v303_reviewer_only.json'])
    pairs=[command[i+1] for i,x in enumerate(command[:-1]) if x=='--scenario-set']
    obj={
        'status':'REVIEW_EVIDENCE_NOT_PRODUCTION_PARITY',
        'source_branch':'experiment/v303-fullflow-review-plan-20261207',
        'scenario':str(SCENARIO.relative_to(ROOT)),
        'launcher_scenario_overrides':pairs,
        'geometry':audit_geometry(),
        'ack_cases':audit_ack_cases(),
        'gpu_executed':False,
        'reviewer_note':'Do not treat passed fixture execution as fixed invalid hop ACK. This explicitly records known failures.',
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({
        'file':str(args.output),'launcher_overrides':obj['launcher_scenario_overrides'],
        'geometry_summary':{k:v for k,v in obj['geometry'].items() if k not in ('target_counts_per_world','note')},
        'ack_cases':obj['ack_cases'],
    },ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
