# V381 Step05 — D3-C01: Count valid GCS recipient requests

**Source:** user-provided V379 149-issue audit, D3-C01.
**Base:** V380 Step04 SHA `6c64f9c5f436231f3517d1a6b20288056a256387`.

## Evidence and root cause

`research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:78-86` incremented `pdr_gcs_requested` **only** when dirty GCS evidence existed and GCS radio mask was **zero**. Valid GCS attempts with mask=1 resolved destination but were not counted. `pdr_gcs_offered` and `received` count separate MAC outcomes and were not affected by the bug.

Direct CPU Warp reproduction seed44, 1env: after one warmup step, all six UAVs had valid GCS recipient masks. At the next step all selected `7=GCS`: `pdr_gcs_offered` advanced 0→6 while `pdr_gcs_requested` delta was 0, contrary to the name and compact3 GCS semantics.

## Minimal correction

In the `code==7` path, when the UAV is alive, increment `pdr_gcs_requested` once whenever there is dirty GCS evidence, regardless of whether the GCS recipient action mask allows sending. Leave `dest_out` validation untouched. Do not touch `pdr_gcs_offered`, PHY/MAC, ACK, route, power, reward or actor.

Do **not** increment only for allowed destinations: requests denied by blackout/route masks are still logical requests; `admitted` and `offered` represent their later outcomes. Do **not** increment again at MAC injection: that would double-count the same request.

## Evidence after patch

- RED test: `tests/test_v381_d3_c01_gcs_request_accounting.py` failed on V380 Step04, showing six real offers with zero newly counted requests.
- GREEN: same test plus V341 recipient mask and V377 Neighbor82 MAC power tests: **42 passed**. Existing packet path and masks unchanged by source diff.
- Only supported CPU Warp tested; GPU/long-horizon parity not claimed.
- This fixes a **metric accounting defect**, not a packet delivery failure. It changes requested counters and production summaries but does not create new requests or packets.

Reconstruct old code without changing working tree:

```bash
git show 6c64f9c:research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py
```
