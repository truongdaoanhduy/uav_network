#!/usr/bin/env python3
"""Carry the immutable 116-claim V383 matrix forward without erasing evidence."""
from __future__ import annotations
import csv
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'docs/v383_cpu_reverification/116_ISSUE_V383_INDEPENDENT_ADJUDICATION.csv'
OUT=Path(__file__).with_name('116_ISSUE_V384_ADJUDICATION.csv')

# Every upgraded status is bounded to the root cause and CPU tests listed here.
# Do NOT mark V3-C08 as fixed: offered-vs-admitted is a scientific metric choice.
CHANGES={
 'V382-V3-C23':('FIX_REPRODUCED_CPU','100-slice PHY airtime no longer resets and event_count remains cumulative',
                 'tests/test_v384_remaining_wave1.py'),
 'V382-V4-C04':('FIX_REPRODUCED_CPU','One global max_events budget for the entire moving-PHY one-second tick',
                 'tests/test_v384_remaining_wave1.py'),
 'V382-V3-C08':('PARTIAL_OR_CONTESTED','Rejected app offers stay in PDR denominator, but only admitted packets register receivable cohort; V382 suggested dropping them entirely, which inflates app PDR',
                 'tests/test_v384_pdr_queue_full.py'),
 'V382-V5-C05':('FIX_REPRODUCED_CPU','Auxiliary reward shaping zeroed on failed worlds, mission component preserved',
                 'tests/test_v384_remaining_wave1.py'),
 'V382-V5-C21':('FIX_REPRODUCED_CPU','Warp DS certainty and complete conflict avoid 0*(-inf) NaN',
                 'tests/test_v384_remaining_wave1.py'),
 'V382-V3-C14':('FIX_REPRODUCED_CPU','Mode-2 union RX intervals include collision/overhearing above CCA; exclude own TX/ACK; cross-slice time preserved',
                 'tests/test_v384_rx_union_energy.py'),
 'V382-V4-C20':('PARTIAL_OR_CONTESTED','CCA-busy RX energy implemented; physical half-duplex sidecar ACK parity remains a deliberate model distinction',
                 'tests/test_v384_rx_union_energy.py'),
 'V382-V3-C03':('FIX_REPRODUCED_CPU','Active Neighbor82 >K selects newest evidence + reserved peer quota, age-based tie rotation; legacy mule packet order unchanged',
                 'tests/test_v384_data_mule_topk.py; tests/test_v302_packet_capacity_profiles.py'),
 'V382-V4-C08':('PARTIAL_OR_CONTESTED','Last actually executed no-preflight movement now penalized with pre-motion battery snapshot; retired stationary peers remain excluded by policy',
                 'tests/test_v384_no_shield_final_step.py'),
 'V382-V4-C09':('FIX_REPRODUCED_CPU','No sensing from outside AoI; final actually executed movement senses with pre-motion battery even when propulsion depletes battery',
                 'tests/test_v384_no_shield_final_step.py'),
}
with SRC.open(newline='',encoding='utf-8-sig') as f:
    data=list(csv.DictReader(f))
assert len(data)==116
assert len({x['ID'] for x in data})==116
for x in data:
    verdict,detail,evidence=CHANGES.get(x['ID'],
        (x['V383_Verdict'],'No V384 independent test; prior verdict remains',x['CPU_Evidence']))
    x['V384_Verdict']=verdict
    x['V384_Change_or_Reason']=detail
    x['V384_CPU_Evidence']=evidence
assert set(CHANGES)<=set(x['ID'] for x in data)
with OUT.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('V384_ADJUDICATION',dict(Counter(x['V384_Verdict'] for x in data)))
