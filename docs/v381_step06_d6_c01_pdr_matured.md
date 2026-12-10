# V381 Step06 — D6-C01: Signed PDR cohort records

**Finding**: `metrics_v312.py:32` used `cohort_seq != 0` with `expiry > now` to report outstanding, even though `pdr_receive_v251` negates the sequence number when the packet reaches GCS.

**RED**: synthetic 1-offer/1-delivery `seq=-7, expiry>now` returned `active_unmatured_cohorts_in_ring=1`, causing `pdr_matured_at_cutoff=False` although all outcomes are already known.

**Fix**: use only `cohort_seq > 0` and `expiry>now`, matching the existing definition of positive sequence as pending. It does not change offered/delivered counters, on-wire packet behavior or cutoff PDR numerator/denominator. 

The existing `test_v312_real_phy_multihop_data_arrival_and_pdr` had a stale assertion that *already-delivered* packets remain unmatured until TTL expiry; it was updated to reflect the corrected meaning, while original packet delivery and delays remain asserted. Without updating that assertion, the regression would enforce the known bug.

**GREEN**: new test covers delivered-negative, pending-positive, and expired-positive records; V312 source-route and V313 metrics regressions: **17 passed, 2 skipped**. Source dependency UavNetSim commit `c2703f24` was checked out before testing (initial 3 pin-test failures were environmental, not code).

**Limits**: No full 10-second timeout ensemble or GPU test; the metric still reports cutoff PDR separately from matured status. The formula `matured_at_cutoff` is true only when cohort registry is valid and no unresolved unexpired offers remain.

**Restore**: `git show 3e4f53b:research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py`.
