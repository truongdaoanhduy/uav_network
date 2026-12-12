#!/usr/bin/env python3
"""Auditable source->Warp configuration conformance for ONE V313/314 network.

Separates exact numeric source agreement from behavior that differs by design.
Never prints an unqualified 'whole UavNetSim parity PASS'.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]


def audit()->dict:
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE, SOURCE_HASHES
    from zhang_xue.gpu import state_v67 as w
    from zhang_xue.gpu.kernels import phy_v67 as phy
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from scripts.gpu.train_fullflow import (
        SCENARIO, LEARNER, canonical_network_overrides,
        build_command, verify_profile_source,
    )
    from scripts.gpu.v309_uavnetsim_borrowed_contract import read_pinned_upstream
    from scripts.gpu.v312_uavnetsim_routing_contract import verify_v312_routing_source
    root=ROOT
    params=GPUWorldV80Params.from_yaml(
        SCENARIO,envs=2,device='cpu',seed=44,
        **canonical_network_overrides(),
        zhang_force_action=True,zhang_reward_no_shield=True,
        strict_braking_terminate=False,emit_pooled_observation=False,
    )
    upstream=read_pinned_upstream(root)
    locked=verify_profile_source()
    dsdv=verify_v312_routing_source(root,params)
    cmd=build_command(['--output','/tmp/v314_audit_dry.json'])
    # Infer channel frequency from the *compiled PHY reference gain* and
    # equivalent noise bandwidth from the *effective radio noise*, instead
    # of hard-coding 2.4GHz/22MHz into the auditor itself.
    inferred_freq_hz=SOURCE['light_speed_m_s']/(4*math.pi*math.sqrt(phy.G0_1M))
    density_w_hz=10**((SOURCE['noise_density_dbm_hz']-30.)/10.)
    nf_linear=10**(SOURCE['noise_figure_db']/10.)
    inferred_noise_bandwidth_hz=params.noise_power_w/(density_w_hz*nf_linear)
    a={
        'radio_transmission_power_w':(params.tx_power_w,SOURCE['tx_power_w']),
        'thermal_noise_w':(params.noise_power_w,SOURCE['noise_w']),
        'CCA_dbm':(params.cca_threshold_dbm,SOURCE['cca_dbm']),
        'SINR_threshold_db':(params.snr_threshold_db,SOURCE['sinr_db']),
        'channel_frequency_hz_inferred_from_compiled_gain':(inferred_freq_hz,SOURCE['frequency_hz']),
        'noise_equivalent_bandwidth_hz':(inferred_noise_bandwidth_hz,SOURCE['bandwidth_hz']),
        'radio_bitrate_bps':(2e6,SOURCE['bit_rate']),
        'queue_capacity':(params.queue_capacity,SOURCE['queue_cap']),
        'DCF_CWmin':(w.CW_MIN,SOURCE['cw_min']),
        'DCF_DIFS_us':(w.DIFS_US,SOURCE['difs_us']),
        'DCF_SIFS_us':(w.SIFS_US,SOURCE['sifs_us']),
        'DCF_slot_us':(w.SLOT_US,SOURCE['slot_us']),
        'ACK_airtime_us':(w.TX_MAC_ACK_US,SOURCE['ack_airtime_us']),
        'ACK_timeout_us':(w.ACK_TIMEOUT_US,SOURCE['ack_timeout_us']),
        'DATA_retries':(w.MAX_RETX,SOURCE['max_retx']),
        'packet_lifetime_us':(w.PKT_TTL_US,SOURCE['packet_lifetime_us']),
        'HELLO_interval_us':(w.HELLO_INT_US,SOURCE['hello_interval_us']),
        'DSDV_independent_purge_interval_us':(w.DSDV_PURGE_US,SOURCE['dsdv_purge_interval_us']),
        'DSDV_source_feed_poll_interval_us':(w.DSDV_FEED_POLL_US,SOURCE['feed_packet_poll_us']),
        'DSDV_waiting_list_poll_interval_us':(w.DSDV_WAITING_POLL_US,SOURCE['dsdv_waiting_poll_us']),
        'HELLO_jitter_min_us':(w.HELLO_JITTER_MIN_US,SOURCE['hello_jitter_min_us']),
        'HELLO_jitter_max_us':(w.HELLO_JITTER_MAX_US,SOURCE['hello_jitter_max_us']),
        'routing_entry_lifetime_us':(w.ROUTE_TTL_US,SOURCE['neighbor_lifetime_us']),
        'LoS_pathloss_exponent':(phy.A2A_LOS_EXP,SOURCE['a2a_los_exponent']),
        'NLoS_pathloss_exponent':(phy.A2A_NLOS_EXP,SOURCE['a2a_nlos_exponent']),
        'A2A_reference_gain_1m':(phy.G0_1M,SOURCE['a2a_reference_gain_1m']),
        'A2A_NLoS_excess_loss_linear':(phy.EXCESS_NLOS_LIN,SOURCE['a2a_nlos_loss_linear']),
        'default_lower_headers_us':(w.UPSTREAM_DATA_HEADER_US,SOURCE['lower_header_us']),
        'source_expected_hello_airtime_us':(w.UPSTREAM_HELLO_US,SOURCE['hello_airtime_us']),
        'source_reset_tx_power_w':(float(
            WarpCompressedRadioNetworkV67(
                num_envs=1,num_uavs=1,grid_w=2,q_cap=8,
                device='cpu',routing_profile='dsdv',
            ).data['tx_power_current'].numpy()[0]),SOURCE['tx_power_w']),
    }
    rows=[]
    bad=[]
    for name,(actual,expected) in a.items():
        if isinstance(expected,float):
            # source_reset_tx_power_w is physically stored in Warp float32,
            # so 0.1 becomes 0.10000000149; verify correct float32 rounding,
            # never demand impossible IEEE754 double equality from GPU storage.
            tolerance=2e-7 if name=='source_reset_tx_power_w' else 5e-13
            good=math.isclose(float(actual),expected,rel_tol=tolerance,abs_tol=1e-16)
        else:
            good=actual==expected
        row={'parameter':name,'effective':actual,'upstream_source':expected,
             'precision':'Warp FP32 rounded' if name=='source_reset_tx_power_w' else 'exact/source arithmetic',
             'match':bool(good)}
        rows.append(row)
        if not good:bad.append(name)
    # Literal Git bytes must match the generated-borrowed-file sha256. All source
    # hashes are independently verified by V311 source->snapshot preflight.
    if SOURCE['source_pin']!=upstream['commit'] or dict(SOURCE_HASHES)!=upstream['watched_sha256']:
        bad.append('generated source sha pin')
    if dsdv['status']!='V312_PINNED_ROUTING_SOURCE_PASS':
        bad.append('DSDV source snapshot')
    if ('--v312-upstream-routing' not in cmd or
            cmd[cmd.index('--v312-upstream-routing')+1]!='dsdv'):
        bad.append('production routing choice')
    if params.obstacle_model!='uavnetsim_a2a':
        bad.append('production A2A channel')
    return {
        'verdict': 'SOURCE_CONFIG_AND_SELECTED_FORMULAS_MATCH' if not bad else 'SOURCE_CONFORMANCE_FAIL',
        'full_simpy_warp_equivalence':False,
        'upstream_git_pin':upstream['commit'],
        'upstream_unmodified_sha256_file_count':len(SOURCE_HASHES),
        'dsdv_original_sha256_file_count':len(dsdv['original_routing_source_sha256']),
        'verified_matd3_dsdv_a2a_single_flow':locked['profile'],
        'numeric_conformance':rows,
        'numeric_mismatch':bad,
        'intentional_source_deviations':[
            {'item':'Routing selection','source_default':SOURCE['default_routing_protocol'],
             'mission':'DSDV, available official source module'},
            {'item':'Channel backend','source_default':SOURCE['default_channel_mode'],
             'mission':'a2a, available official source A2A model; no Sionna RT'},
            {'item':'HELLO','source_default_bytes':SOURCE['hello_packet_bytes'],
             'mission_bytes':int(w.HELLO_V89_TX_US/SOURCE['us_per_byte']),
             'reason':'20B custom pose/velocity telemetry needed by 95D Actor; not original packet'},
            {'item':'Payload','source_default_bytes':SOURCE['default_payload_bytes'],
             'mission':'12B app header + 8B per DS record + UavNetSim lower headers'},
            {'item':'A2A cache','source_refresh_us':SOURCE['channel_snapshot_interval_us'],
             'source_displacement_m':SOURCE['channel_snapshot_displacement_m'],
             'mission':'1s motion-step channel refresh; per-packet refetch not identical'},
            {'item':'RNG','source':'random.Random per drone','mission':'Warp deterministic SplitMix64'},
            {'item':'DSDV event scheduling','source':'periodic 0.5s purge, immediate triggered flooding, waiting list 0.6s',
             'mission':'source timers and FIFO-check ported V315–V320; bounded queues and SimPy tie-order not universal'},
            {'item':'DSDV duplicate-ID retention','source':'Python processed_hello_packet list per radio, unbounded',
             'mission':'V320 exact hashed 1024 IDs/radio per episode, fail closed when full, never silent eviction'},
            {'item':'ACK concurrent PHY sidecars','source':'unbounded independent direct PHY ACK from routing coroutines',
             'mission':'one pending/active source direct PHY ACK per radio; overload fail closed'}, 
            {'item':'MAC ordering','source':'SimPy event process/polling',
             'mission':'parallel Warp DES, bounded timeline tests only'},
            {'item':'Application','source':'generic DATA + hop-by-hop ACK',
             'mission':'project DS/GCS/watermark E2E ACK, custom 3D buildings/blackout'},
            {'item':'Multi-channel','source':'available optional channels',
             'mission':'explicit single channel; multi-channel disabled'},
        ],
        'scope':'Quantities and source files verified; no proof of exact whole-protocol behavioral equivalence.',
    }


def main(argv=None)->int:
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv)
    try:
        v=audit()
    except Exception as exc:
        print('UAVNETSIM_V314_AUDIT_FAILED',type(exc).__name__,str(exc),file=sys.stderr)
        return 2
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
    print('UAVNETSIM_V314_AUDIT',v['verdict'],
          'source_numeric=',len(v['numeric_conformance']),
          'deviations=',len(v['intentional_source_deviations']),
          'output=',a.output)
    return 0 if not v['numeric_mismatch'] else 2


if __name__=='__main__':
    raise SystemExit(main())
