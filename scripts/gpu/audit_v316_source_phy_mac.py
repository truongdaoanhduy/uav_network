#!/usr/bin/env python3
"""V316 fixed-scope ORIGINAL UavNetSim SimPy vs Warp PHY/MAC parity certificate.

Controlled original upstream classes: CsmaCa, Channel, Drone.feed_packet,
Greedy/static routing packet-reception wrapper. MAC backoff first 2/3 draws
are aligned by test preimages (not same RNG implementation). Dynamic DSDV,
mobile A2A cache, original unbounded queues and application network protocol
are OUT OF SCOPE, never report general full-UavNetSim equality.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'research/zhang_xue/src'))
from scripts.gpu.audit_v315_mac_traces import run_case
from scripts.gpu.train_fullflow import verify_profile_source

PIN='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
def main(argv=None):
 p=argparse.ArgumentParser()
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--device',default='cpu')
 args=p.parse_args(argv)
 actual=subprocess.check_output(
     ['git','-C',str(ROOT/'third_party/UavNetSim'),'rev-parse','HEAD'],
     text=True).strip()
 assert actual==PIN,(actual,PIN)
 dirty=subprocess.check_output(
     ['git','-C',str(ROOT/'third_party/UavNetSim'),'status','--porcelain'],
     text=True).strip()
 assert not dirty,'Original upstream UavNetSim code is dirty'
 source=verify_profile_source()
 reports=[]
 for payload in (20,508):
  for hops in range(1,7):
   r=run_case(num_hops=hops,device=args.device,
              stop_us=60_000,payload_bytes=payload)
   equal=r['data_trace_exact'] and r['ack_trace_exact']
   equal=equal and r['source_unique_delivered']==r['warp_unique_delivered']
   equal=equal and r['source_same_radio_ack_data_overlap_us']==r['warp_same_radio_ack_data_overlap_us']
   equal=equal and r['warp_overflow_at_stop']==0
   reports.append({'payload_bytes':payload,'hops':hops,'passed':equal,'trace':r})
 result={
  'test_type':'actual upstream SimPy Channel/CsmaCa/Drone/feed_packet vs Warp controlled static A2A',
  'source_git_pin':actual,'original_source_dirty':False,
  'source_guard':source,'device':args.device,
  'case_count':len(reports),'case_passed':sum(x['passed'] for x in reports),
  'all_controlled_cases_pass':all(x['passed'] for x in reports),
  'data_and_ack_start_end_exact':all(x['passed'] for x in reports),
  'entire_UavNetSim_event_parity_proven':False,
  'not_proven':['dynamic DSDV including wait-list 0.6s',
    'many flows/high-load arbitrary random traffic',
    'Python random.Random vs Warp SplitMix64 without draw control',
    'unbounded SimPy queue vs finite Warp FIFO',
    'SimPy event ordering under tied and simultaneous events',
    'A2A cache and midstep moving-geometry updates',
    'UavNetSim generic packets vs DS/AoI/GCS custom app payload',
    'every full-horizon episode/learning outcome'],
  'cases':reports
 }
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(result,indent=2)+'\n')
 print('SOURCE_PIN',actual,'DEVICE',args.device,
       'PASS',result['case_passed'],'/',result['case_count'],
       'FULL_EQUIVALENCE_PROVEN',False,'REPORT',args.output)
 return 0 if result['all_controlled_cases_pass'] else 1

if __name__=='__main__':
 sys.exit(main())
