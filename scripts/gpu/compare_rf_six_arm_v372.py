#!/usr/bin/env python3
"""V372 real CPU Warp networking + moving UAV + six MATD3 RF-action ablations."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

MODES=("fixed_both_learn_route","fixed_hello_learn_data","learned_both")
CAPS=(.1,.5)
ENERGY_DRAIN_FIELDS=("energy_flight_j","energy_hello_tx_j","energy_data_tx_j",
 "energy_ack_tx_j","energy_rx_idle_j","energy_radio_unattributed_j",
 "energy_retired_reserve_j","energy_battery_rounding_j")
SUM_FIELDS=("gcs_packets","peer_packets","hello_packets","gcs_max_count_gain",
 "peer_max_count_gain","mac_retries","radio_energy_j","reward_total",
 "mission_reward_total","training_updates","candidate_peer_decisions",
 "candidate_gcs_decisions","candidate_silent_decisions",
 "energy_hello_tx_j","energy_data_tx_j","energy_ack_tx_j",
 "energy_rx_idle_j","energy_flight_j","energy_total_battery_drain_j",
 "energy_radio_unattributed_j","energy_retired_reserve_j",
 "energy_battery_rounding_j","energy_total_consumed_j",
 "total_uav_distance_m","active_uav_seconds",
 "hello_tx_airtime_us","data_tx_airtime_us","uav_total_tx_airtime_us")
def compare_six_v372(*,seeds=(44,55,66,77),envs=4,steps=40,
    hello_frame_bytes=90,actor_obs_mode="nopeer60",batch_size=8,
    learner_device="cpu"):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("Unique nonempty training seeds required")
    if (hello_frame_bytes,actor_obs_mode) not in ((90,"nopeer60"),(110,"compact90")):
        raise ValueError("Matched HELLO frame + Actor input pair required")
    if envs<=0 or not 1<=steps<=1000 or batch_size<=0:
        raise ValueError("Invalid experiment size")
    runs=[]
    for seed in seeds:
        for cap in CAPS:
            for mode in MODES:
                row=run_one_hop_cpu_v365(
                    envs=envs,steps=steps,seed=seed,batch_size=batch_size,
                    learning_starts=2,updates_per_step=1,learner_device=learner_device,
                    hello_frame_bytes=hello_frame_bytes,actor_obs_mode=actor_obs_mode,
                    power_mode=mode,max_learned_power_w=cap,
                    fixed_hello_w_override=(cap if mode=="fixed_hello_learn_data" else None))
                if row["mac_overflow_worlds"]:
                    raise RuntimeError(f"MAC overflow: {seed=} {cap=} {mode=}")
                if row["max_p_hello_setting_w"]>cap+1e-6 or row["max_p_data_setting_w"]>cap+1e-6:
                    raise RuntimeError("Unequal power budgets")
                runs.append(dict(seed=seed,max_rf_w=cap,power_mode=mode,
                    fixed_hello_w=row["fixed_hello_power_w"],
                    fixed_data_w=row["fixed_data_power_w"],
                    learned_continuous_dim=row["actor_continuous_learned_dim"],
                    mean_p_hello_w=row["mean_p_hello_w"],
                    mean_p_data_w=row["mean_p_data_w"],
                    max_p_hello_setting_w=row["max_p_hello_setting_w"],
                    max_p_data_setting_w=row["max_p_data_setting_w"],
                    **{k:row[k] for k in SUM_FIELDS}))
    by_cap_w={}
    for cap in CAPS:
        arm={}
        for mode in MODES:
            group=[x for x in runs if x["max_rf_w"]==cap and x["power_mode"]==mode]
            out={k:sum(x[k] for x in group) for k in SUM_FIELDS}
            out["mean_p_hello_w"]=sum(x["mean_p_hello_w"] for x in group)/len(group)
            out["mean_p_data_w"]=sum(x["mean_p_data_w"] for x in group)/len(group)
            out["max_p_hello_setting_w"]=max(x["max_p_hello_setting_w"] for x in group)
            out["max_p_data_setting_w"]=max(x["max_p_data_setting_w"] for x in group)
            total=out["energy_total_battery_drain_j"]
            out["battery_fraction_percent"]={
                k:100*out[k]/total for k in ENERGY_DRAIN_FIELDS
            }
            out["battery_j_per_uav_second"]=total/(len(seeds)*envs*steps*6)
            arm[mode]=out
        by_cap_w[str(cap)]=arm
    return dict(schema="V397_SIX_POWER_MODES_CURRENT_ENERGY_LEDGER",
        note="Ablation of 3 trained Actor modes x 2 common maximum RF power levels; no PDR parity or policy convergence claim.",
        seeds=list(seeds),envs=envs,steps=steps,world_device="cpu",
        learner_device=learner_device,hello_frame_bytes=hello_frame_bytes,
        actor_obs_mode=actor_obs_mode,rf_caps_w=list(CAPS),
        data_and_hello_same_cap_within_each_trial=True,
        active_control_modes=list(MODES),full_training_completed=False,
        battery_measured_from_real_world_before_after_each_step=True,
        battery_fraction_note="Drain includes physical consumption, retired reserve and signed FP32 battery rounding. ACK is counted once as energy_ack_tx_j; the deprecated energy_other_tx_j alias is not a second component.",
        full_depletion_in_this_trial=False,
        runs=runs,by_cap_w=by_cap_w)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[44,55,66,77])
    p.add_argument("--envs",type=int,default=4)
    p.add_argument("--steps",type=int,default=40)
    p.add_argument("--hello-frame-bytes",type=int,choices=(90,110),default=90)
    p.add_argument("--actor-obs-mode",choices=("nopeer60","compact90"),default="nopeer60")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--learner-device",choices=("cpu","cuda:0"),default="cpu")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    data=compare_six_v372(seeds=tuple(a.seeds),envs=a.envs,steps=a.steps,
        hello_frame_bytes=a.hello_frame_bytes,actor_obs_mode=a.actor_obs_mode,
        batch_size=a.batch_size,learner_device=a.learner_device)
    serialized=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if a.output:
        if a.output.exists():raise ValueError("Refuse overwrite benchmark evidence")
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(serialized)
    print(serialized)
if __name__=="__main__":main()
