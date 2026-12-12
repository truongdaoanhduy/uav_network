"""D5-11: resolve all four motion-ablation flags once, before World reset."""
from __future__ import annotations
import math
import os

FLAGS=('UAV_V215_DISK_MODE','UAV_V215_DISK_PENALTY_WEIGHT',
       'UAV_V215_DISK_PENALTY_SQUARED','UAV_V218_ACCEL_MODE')

def resolve_motion_ablation_v395(zhang_force_action:bool)->dict:
    snapshot={key:os.environ.get(key,'0') for key in FLAGS}
    mode_text,weight_text,squared_text,accel_text=(snapshot[k] for k in FLAGS)
    if mode_text not in ('0','1','2','3'):
        raise ValueError('UAV_V215_DISK_MODE must be 0/1/2/3')
    try:weight=float(weight_text)
    except (ValueError,TypeError) as exc:
        raise ValueError('Invalid V215 penalty weight') from exc
    if not math.isfinite(weight) or not 0.0<=weight<=2.0:
        raise ValueError('Invalid V215 penalty weight')
    if squared_text not in ('0','1'):
        raise ValueError('Invalid V215 penalty form')
    if accel_text not in ('0','1','2'):
        raise ValueError('UAV_V218_ACCEL_MODE must be 0/1/2')
    disk_mode=int(mode_text)
    accel_mode=int(accel_text)
    if disk_mode and weight:
        raise ValueError('V215 do not conflate bijective decoder with radial penalty')
    if zhang_force_action:
        if accel_mode or disk_mode or weight:
            raise ValueError('Zhang force action cannot combine with V218 acceleration / V215 action decoding')
        accel_mode=3
    if accel_mode and (disk_mode or weight):
        raise ValueError('V218 acceleration space cannot combine with V215 projection or reward penalty')
    return dict(disk_mode=disk_mode,disk_weight=weight,squared_text=squared_text,
                accel_mode=accel_mode,env_snapshot=snapshot)


def motion_ablation_snapshot_for_contract_v395(world)->dict:
    """Neighbor82 has a frozen replay contract; legacy sees current flags."""
    if getattr(world,'_motion_ablation_frozen_v395',False):
        return dict(world._motion_ablation_v80['env_snapshot'])
    return {k:os.environ.get(k,'0') for k in FLAGS}
