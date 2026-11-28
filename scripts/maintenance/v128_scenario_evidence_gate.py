#!/usr/bin/env python3
"""Strict V128 evidence gate: honest distinction between code PASS and science PENDING.

Does not modify source, active YAML, or baseline learner. Never emits scenario_frozen=True.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT/'outputs/v127_audit_and_action_pilot/V127_CONSOLIDATED_CONFLICTS_C01_C102.json'
PILOT = ROOT/'outputs/v127_audit_and_action_pilot/V127_ACTION_PILOT_CRN_RESULTS.json'
BASE = ROOT/'research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml'
RF = ROOT/'research/zhang_xue/configs/scenario_v105_ds_rf_stress_1km.yaml'
ALGOS = ROOT/'uav_network/algorithms'
EXPECTED_BASE='3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5'
EXPECTED_RF='3ee084e793716baa9ea83d842af0b51345690fdb8156ab0e5c527739ad033b76'
REVIEW_EVEN_IF_RETIRED={'C49','C51','C59','C60','C63','C71','C89'}

# All 8 gates intentionally require independent evidence. Unit tests are not sufficient.
GATES={
'G01':('DS temporal correlation and independent origin provenance', 'OPEN_UNCALIBRATED'),
'G02':('Camera Pd/Pf based on sensor/altitude/speed calibration', 'OPEN_UNCALIBRATED'),
'G03':('RF propagation and aircraft energy model measured/scenario sensitivity', 'OPEN_UNCALIBRATED'),
'G04':('Identical payload, queue, and event timeline vs upstream UavNetSim SimPy', 'OPEN_EVENT_PARITY'),
'G05':('CPU-Warp whole-world aligned transitions (not just 4096x900 invariant sweep)', 'OPEN_WORLD_PARITY'),
'G06':('Full 900-step independent non-oracle maps and mission success/AUC', 'OPEN_MISSION_EVIDENCE'),
'G07':('Current DS active vs ever-latched target success formalized', 'OPEN_SUCCESS_CONTRACT'),
'G08':('Pure XY continuous actor ABI with fixed local comm controller acceptance', 'PARTIAL_ABI_VERIFIED'),
}

def digest(p:Path): return hashlib.sha256(p.read_bytes()).hexdigest()
def assess():
    reg=json.loads(REG.read_text());pilot=json.loads(PILOT.read_text())
    records=reg['conflicts']
    assert set(x['id'] for x in records)=={f'C{i:02d}' for i in range(1,103)}
    assert sum(reg['bucket_counts'].values())==102
    assert dict(Counter(x['v127_bucket'] for x in records))==reg['bucket_counts']
    base,rf=digest(BASE),digest(RF)
    assert base==EXPECTED_BASE and rf==EXPECTED_RF
    files=sorted(ALGOS.rglob('*.py'))
    assert len(files)==30
    fingerprint=hashlib.sha256(''.join(f'{p.relative_to(ROOT).as_posix()}:{digest(p)}\n' for p in files).encode()).hexdigest()
    return {
       'gate':'V128_SCENARIO_FIRST_SCIENTIFIC_REVIEW',
       'scenario_frozen':False,'training_authorized':False,'original_zip':'V127',
       'verified':{'manifest_at_original_extract':'461/461 source + 140/140 research',
       'canonical_base_sha256':base,'rf_sha256':rf,'algorithms_30_py_fingerprint':fingerprint,
       'v127_bucket_counts':reg['bucket_counts'],'v127_pilot_n_seeds':len(pilot['seeds']),
       'v127_pilot_has_per_seed_raw_runs':bool(pilot.get('raw_runs'))},
       'critical_new_findings':[
       'V127 claim mf_wide<=0.60 forces zoom narrow is mathematically false: 3 positive samples yield mT=0.936',
       'V127 0 FP on 3 seeds is not evidence of population-wide 100 percent FP elimination',
       'V127 pilot has aggregated JSON without per-seed raw sample records or pilot runner in source tree',
       'Using CRN reduces confounding/variance but does not eliminate physical randomness',
       'V127 category RETIRED_OR_LOCKED_SCOPE includes in-scope concerns requiring re-review',
       'V127 C102 source string regression is not CPU/GPU event-level parity',
       ],
       'reopen_for_documentation':sorted(REVIEW_EVEN_IF_RETIRED),
       'gates':{k:{'scope':v[0],'status':v[1]} for k,v in GATES.items()},
       'allowed_next':'Run independent G01-G07 acceptance and keep XY-only DS baseline unchanged',
    }

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    data=assess();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print('V128_EVIDENCE_AUDIT_PASS_BUT_SCIENCE_NOT_FROZEN',a.output)
if __name__=='__main__':main()
