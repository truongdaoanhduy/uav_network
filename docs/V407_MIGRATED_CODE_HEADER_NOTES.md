# V407 code header migration preserving V365 model semantics

## scripts/gpu/one_hop_world_v365.py

"""V365 OPTIONAL one-radio-hop, learned DS dissemination. V364 unchanged.

Action meaning differs from V364: code 1..6 selects the *immediate receiving*
UAV, 7 selects the GCS only when one-hop reachable, 0 stays silent. The
selected recipient is the application destination for THIS hop. A peer first
accepts and merges original-source DS. ONLY a later learned action of that
peer may repackage/retransmit its ledger to another peer or the GCS.

In legacy HELLO90/110 baseline, DSDV runs for discovery/reverse ACK. In
V379 Neighbor82 there is NO distance-vector discovery, only direct neighbor
HELLO; source-compatible mode-2 MAC/ACK code is retained. An
optional per-packet visited-mask GUARD prevents the existing DSDV MAC from
auto-forwarding in-flight DATA through an unselected intermediate receiver.
This is per-step application-level relay, NOT a full per-packet policy embedded
into the asynchronous MAC, and must not be advertised as pure DSDV-free RL.
The legacy MAC records such blocked relays as `stats_loop` (visited guard).
"""

## scripts/gpu/train_one_hop_power_v365.py

"""CPU one-hop DS training with two RF power actions and 8-way recipient.

Neighbor82 discovers direct HELLO senders. Successful peer delivery merges
source-provenanced DS; forwarding requires that receiver's later Actor action.
Fixed-100mW mode is evaluation only. CUDA parity/full training are separate gates.
"""

