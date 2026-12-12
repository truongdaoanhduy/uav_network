#!/usr/bin/env python3
"""V373 nine-arm source ACK comparison; same max event budget for ALL arms.

Cap100mW: fixed, DATA learned, both learned; ACK100.
Cap500mW: repeat the same three policies under ACK100 (V372 control)
and ACK500 (both direct hop and queued application E2E ACK stronger).
CPU Warp only; policy still early-training, no convergence claim.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

MODES=("fixed_both_learn_route","fixed_hello_learn_data","learned_both")
METRICS=("gcs_packets","peer_packets","gcs_max_count_gain","peer_max_count_gain",
 "hello_packets","mac_retries","ack_phy_ok","ack_phy_fail","app_e2e_acks_accepted",
 "ack_tx_airtime_us","hello_tx_airtime_us","data_tx_airtime_us",
 "uav_total_tx_airtime_us","energy_ack_tx_j","energy_hello_tx_j",
 "energy_data_tx_j","energy_rx_idle_j","energy_flight_j",
 "energy_total_battery_drain_j","radio_energy_j","reward_total",
 "training_updates","total_uav_distance_m","candidate_peer_decisions",
 "candidate_gcs_decisions","candidate_silent_decisions")
def compare_ack_ablations_v373(*,seeds=(44,55,66,77),envs=4,steps=40,
    batch_size=8,hello_frame_bytes=90,actor_obs_mode="nopeer60",
    max_events_per_step=16384,learner_device="cpu"):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError('Unique nonempty seeds required')
    if (hello_frame_bytes,actor_obs_mode) not in ((90,"nopeer60"),(110,"compact90")):
        raise ValueError('Matched HELLO packet and Actor observation needed')
    if not (1<=envs<=1024 and 1<=steps<=1000 and batch_size>0):
        raise ValueError('Invalid bounded pilot settings')
    if type(max_events_per_step) is not int or not 4096<=max_events_per_step<=32768:
        raise ValueError('max_events_per_step outside [4096,32768]')
    runs=[]
    experiments=((.1,.1,.1),(.5,.1,.1),(.5,.5,.1),(.5,.5,.5))
    for seed in seeds:
        for cap,gcs,ack in experiments:
            for mode in MODES:
                v=run_one_hop_cpu_v365(
                    seed=seed,envs=envs,steps=steps,batch_size=batch_size,
                    learner_device=learner_device,learning_starts=2,
                    updates_per_step=1,max_learned_power_w=cap,
                    power_mode=mode,hello_frame_bytes=hello_frame_bytes,
                    actor_obs_mode=actor_obs_mode,
                    fixed_hello_w_override=cap if mode=='fixed_hello_learn_data' else None,
                    ack_power_w=ack,max_events_per_step=max_events_per_step,
                    gcs_hello_power_w=gcs)
                if v["mac_overflow_worlds"]:
                    raise RuntimeError("Invalid result: MAC overflow")
                if v["max_p_data_setting_w"]>cap+1e-6 or v["max_p_hello_setting_w"]>cap+1e-6:
                    raise RuntimeError("HELLO/DATA power cap was violated")
                runs.append(dict(
                    seed=seed,hello_data_power_cap_w=cap,ack_power_w=ack,
                    gcs_hello_power_w=gcs,
                    max_rf_w=cap,power_mode=mode,
                    data_and_hello_same_cap=True,
                    mean_p_hello_w=v["mean_p_hello_w"],
                    mean_p_data_w=v["mean_p_data_w"],
                    **{k:v[k] for k in METRICS},
                ))
    groups={}
    for cap,gcs,ack in experiments:
        pair=f'{cap}_{gcs}_{ack}'
        groups[pair]={}
        for mode in MODES:
            matches=[v for v in runs if v['hello_data_power_cap_w']==cap
                     and v['gcs_hello_power_w']==gcs
                     and v['ack_power_w']==ack and v['power_mode']==mode]
            out={k:sum(v[k] for v in matches) for k in METRICS}
            out["mean_p_hello_w"]=sum(v["mean_p_hello_w"] for v in matches)/len(matches)
            out["mean_p_data_w"]=sum(v["mean_p_data_w"] for v in matches)/len(matches)
            out["ack_phy_success_rate"]=(
                out["ack_phy_ok"]/(out["ack_phy_ok"]+out["ack_phy_fail"])
                if out["ack_phy_ok"]+out["ack_phy_fail"] else None)
            out["flight_percent_battery"]=100*out["energy_flight_j"]/out["energy_total_battery_drain_j"]
            out["ack_tx_percent_battery"]=100*out["energy_ack_tx_j"]/out["energy_total_battery_drain_j"]
            groups[pair][mode]=out
    return dict(
        schema="V373_NINE_ARM_SAME_HELLO_DATA_ACK_ABLATION",
        seed_list=list(seeds),envs=envs,steps=steps,batch_size=batch_size,
        max_events_per_step=max_events_per_step,
        hello_frame_bytes=hello_frame_bytes,actor_obs_mode=actor_obs_mode,
        cpu_world=True,learner_device=learner_device,
        caveat="Actual CPU PHY/MAC; training pilot only, not policy convergence. Data/ACK receiver channel changes with ACK power.",
        previous_4096_event_cap_invalid_at_500mw_ack=False,
        note_on_old_4096_failure='Old ACK self-interference bug caused invalid MAC events, not the 4096 event budget. After bug fix, 4096 also passes verified smoke.',
        ack_is_fixed_not_actor_action=True,
        ack_controls_both_direct_hop_and_app_e2e=True,
        gcs_control_hello_matched_with_cap_in_new_pilot=True,
        experimental_groups=[dict(cap=cap,gcs_hello=gcs,ack=ack) for cap,gcs,ack in experiments],
        full_training_finished=False,runs=runs,by_pair=groups)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[44,55,66,77])
    p.add_argument('--envs',type=int,default=4)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--hello-frame-bytes',type=int,choices=(90,110),default=90)
    p.add_argument('--actor-obs-mode',choices=('nopeer60','compact90'),default='nopeer60')
    p.add_argument('--max-events-per-step',type=int,default=16384)
    p.add_argument('--learner-device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    v=compare_ack_ablations_v373(seeds=tuple(a.seeds),envs=a.envs,
        steps=a.steps,batch_size=a.batch_size,hello_frame_bytes=a.hello_frame_bytes,
        actor_obs_mode=a.actor_obs_mode,max_events_per_step=a.max_events_per_step,
        learner_device=a.learner_device)
    result=json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if a.output:
        if a.output.exists():raise ValueError('Refuse benchmark overwrite')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(result)
    print(result)
if __name__=="__main__":
    main()
