"""V308 P0 Full-Timeline Packet-Event Parity Harness:
Warp GPU (V307 opt-in) vs unmodified third_party/UavNetSim (SimPy).

Implements the 6-scenario End-to-End Full-Timeline Parity Contract:
  - Part A (MUST MATCH under V307 opt-in flags):
      S1: Single-hop clean unicast (airtime, SIFS, ACK, E2E delay <= 20 us).
      S2: Hidden-terminal partial overlap (DATA 2264 us + ACK 120 us / HELLO 440 us).
      S3: 2-hop relay with queue-full rejection (custody & admission MAC ACK, no blackhole).
      S4: ACK loss + 4 retries (5 TX attempts, BEB CW 31->63->127->255->511 in [0, CW-1]).
      S5: Multi-flow contention (5 senders + GCS over 1.0 s: PDR, retry, throughput, E2E delay).
      S6: Same-slot collision with >6 dB power delta (capture symmetry across radio index order).
  - Part B (DELIBERATE ARCHITECTURAL DIVERGENCES, explicitly asserted/documented):
      - SimPy increase_ttl() per MAC retry vs Warp hop-only TTL (asserted in S4).
      - SimPy 20 us wait_idle_channel / 10 us feed_packet polling vs Warp 1 us exact DES.
      - Single-lock without late preemption (covered in V307 unit suite) & strict half-duplex.

Implementation is split into nearby support modules; test node IDs stay here.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests._v420_v308_support import *
from tests._v420_v308_trace import *
from tests._v420_v308_simpy import *
from tests._v420_v308_cases_1 import *
from tests._v420_v308_cases_2 import *
from tests._v420_v308_cases_3 import *
