# V382 Step08 — D3-C02: HELLO82 cannot operate with telemetry disabled

## Reproduction
Direct `WarpCompressedRadioNetworkV67` configuration with `neighbor82_v377=True, routing_profile='neighbor82', enable_peer_telemetry=False`, 3 UAV + GCS, gain 1e-8 on chain links and 1.2 s event simulation generated 12 HELLO messages but left `route_hop[0,1] == -1` and `route_seq[0,1] == -1`. The same setup with `enable_peer_telemetry=True` generated 12 HELLO and installed direct neighbor 0→1 (`route_hop=1`, sequence=5). Source `mac_v67.py` snapshots HELLO payload only if telemetry is enabled, but `routing_v312.py` expects the transmitted snapshot for Neighbor82 direct sequence freshness.

## Fix and rejected alternatives
Reject the impossible combination in `runtime_v67.py` constructor before any buffers are allocated, including the compatibility `routing_profile='dsdv'` + `neighbor82_v377=True` alias. A HELLO82 frame implies the 20-byte pose and timestamp. **Do not silently coerce `enable_peer_telemetry=False` to `True`**: this hides configuration mistakes and changes experiment conditions. **Do not remove the receiver's sequence freshness checks**: that would allow duplicate/stale HELLO packets to refresh expiry.

The active 6-UAV Neighbor82 production world already sets telemetry enabled, so its existing behavior is unchanged. If a future mode wants HELLO82 without pose/timestamp, that is a new wire protocol and should use a different frame size and schema.

## Verification
RED test initially failed (2 cases were accepted with telemetry disabled), then GREEN 31 passed combining 3 new contract tests, V377 Neighbor82 power and V379 neighbor routes. CPU only; CUDA parity NOT_RUN. Source baseline preserved at `d67bba1`.
