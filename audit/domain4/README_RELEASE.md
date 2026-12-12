# V394 D4 — Complete source & audit release

- Production: Neighbor82; DSDV legacy only for source UavNetSim comparison.
- Base D3 commit: `f6cf829c42f17310985e690aa7558284eefc255e`.
- D4 branch: `fix/v394-domain4-cpu-20261211`.
- CPU selected regression: `FINAL_D1_D2_D3_D4_CPU_REGRESSIONS.log` — 388 passed, 143 subtests passed.
- Real traffic: `D4_REAL_NEIGHBOR82_18_STEP_REPRODUCED.log` — GCS DATA=102, E2E_ACK=102, overflow=0, 51 GCS DS cells.
- Issue table: `STATUS_20.csv`, `STATUS_20.json` (16 CPU_PASS, 4 PARTIAL_CPU_PASS).
- Explain failures and unresolved issues: `REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.
- Pinned UavNetSim: `third_party/UavNetSim` at `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.

Do not interpret selected CPU pass as GPU proof, moving-channel packet-trace parity, or support of full mission for other than six UAVs.

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v394_domain4*.py
/home/aduy/miniconda3/bin/python audit/domain4/REPRODUCE_NEIGHBOR82_18_STEP.py
```
