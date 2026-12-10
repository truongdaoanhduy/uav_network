# V381 Step07 — D6-C03 / D3-C04: separate Neighbor82 packet metrics

**Base:** V381 Step06 `71bad637549004fde725d09c46ffdbcf6e92013c`.

## Root cause and RED evidence

`metrics_v312.read_uavnetsim_gcs_metrics_v312` accepts only source-style `greedy/dsdv`, and `metrics_v313.read_production_metrics` accepts only source DSDV. V379 direct Neighbor82 is a distinct protocol; the readers intentionally rejected it with `ValueError`. This protected DSDV parity provenance but left Neighbor82 without corresponding production data summaries. This is a **missing adapter**, not evidence that existing DATA/ACK counters are wrong.

## Repair rationale

Add explicit protocol-specific entrypoints `read_neighbor82_gcs_metrics_v381` and `read_neighbor82_production_metrics_v381`, using shared packet-accounting helper functions, while keeping the DSDV-only readers strict and maintaining historical DSDV output. Explicitly mark Neighbor82 GCS packet metrics as actor-selected routing, **not** UavNetSim DSDV event parity. Relabel inherited DSDV FIFO counters as `legacy_storage_*`, not actual DSDV trigger traffic.

Do **not** simply add `neighbor82` to old reader guards and keep their DSDV title/contract. That would silently publish inaccurate scientific provenance. No kernel/PHY, action, power, battery, or reward changed.

## Tests

- RED: dedicated new test module initially could not import Neighbor82 readers, confirming absence.
- GREEN: 20 passed, 2 skipped on dedicated Neighbor82 and old source-route/production metric tests. Old functions still reject Neighbor82; new functions still reject DSDV.
- Real 2env x 3step CPU Neighbor82 network: validates per-world and aggregate offered/received counter alignment, labels, and absence of full UavNetSim equivalence claims.
- CUDA/20k-episode parity NOT_RUN; reader reports cutoff PDR separately from maturity. Additional long-run cohort/terminal test desirable.

**Restore parent**: `git show 71bad63:research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py` and `metrics_v312.py`.
