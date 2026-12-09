#!/usr/bin/env python3
"""V373 moving six-UAV real MAC to battery-empty: ACK0.1W vs ACK0.5W.

Same seed, identical nominal velocity/orbit controller, DATA and HELLO
both capped AND FIXED to either 0.1 or 0.5 W. ACK (both hop and E2E) is
independently controlled at 0.1 or 0.5 W. Not a trained MATD3 evaluation.
Safety reserve disabled only to measure physical exhaustion; no resets.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from scripts.gpu.moving_network_endurance_v372 import orbit_until_empty_v372

def moving_ack_endurance_v373(*,frame_bytes=90,seed=44,
                             steps=1800,max_events_per_step=16384):
    cases=((.1,.1,.1),(.5,.1,.1),(.5,.5,.1),(.5,.5,.5))
    results=[]
    for cap,gcs,ack in cases:
        row=orbit_until_empty_v372(
            power_w=cap,frame_bytes=frame_bytes,seed=seed,
            extended_horizon=steps,step_limit=steps,speed_mps=3.,
            ack_power_w=ack,gcs_hello_power_w=gcs,
            max_events_per_step=max_events_per_step)
        if row["status"]!="all_batteries_physically_empty":
            raise RuntimeError(f'Battery test incomplete: {cap=} {ack=} {row["status"]}')
        if row["steps_with_actual_data_rf_transmission"]<100:
            raise RuntimeError("Insufficient real DATA traffic")
        results.append(row)
    return dict(schema="V373_SAME_MOTION_BOTH_RF_AND_ACK_BATTERY_EMPTY",
        seed=seed,frame_bytes=frame_bytes,max_events_per_step=max_events_per_step,
        same_nominal_orbit=True,all_six_batteries_physical_zero=True,
        not_matd3_training=True,results=results,comparison={
            "cap500_GCSHELLO500_ACK500_minus_GCSHELLO500_ACK100_lifetime_steps":
                results[3]["elapsed_steps"]-results[2]["elapsed_steps"],
            "cap500_GCSHELLO500_ACK500_minus_GCSHELLO500_ACK100_battery_j_step1000_per_first_uav":
                results[3]["battery_j_at_step_1000_per_uav"][0]-
                results[2]["battery_j_at_step_1000_per_uav"][0],
            "cap500_GCSHELLO500_ACK500_minus_GCSHELLO500_ACK100_mac_retry":
                results[3]["mac_retries"]-results[2]["mac_retries"],
            "cap500_GCSHELLO500_ACK500_minus_GCSHELLO500_ACK100_ACK_phy_fail":
                results[3]["ack_phy_fail"]-results[2]["ack_phy_fail"],
            "cap500_GCSHELLO500_ACK500_minus_GCSHELLO500_ACK100_gcs_delivered":
                results[3]["gcs_delivered"]-results[2]["gcs_delivered"],
        })
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frame-bytes',type=int,choices=(90,110),default=90)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--max-events-per-step',type=int,default=16384)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    v=moving_ack_endurance_v373(frame_bytes=a.frame_bytes,seed=a.seed,
         steps=a.steps,max_events_per_step=a.max_events_per_step)
    content=json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.output:
        if a.output.exists():raise ValueError('Refuse overwrite')
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(content)
    print(content)
if __name__=='__main__':
    main()
