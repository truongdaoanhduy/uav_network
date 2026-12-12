# CPU evidence terminal outcomes and scope

- V392 initial feature RED: 4 FAIL before new action/PHY/replay implemented.
- V392 early feature GREEN: 4 PASS.
- Historical targeted ACK/energy/replay: 43 PASS, 0 FAIL.
- New V392 regression tests (4+3+2+2): 11 PASS (covered again in full gate).
- Initial broad CPU FAIL: 1300 PASS, 1 module-size FAIL, 74 SKIP, 20 deselected; preserved log.
- Extracted modules under limit; temporary DSDV snapshot bug fixed, 36 PASS, 1 SKIP in focused mix.
- Final broad CPU: 1301 PASS, 74 SKIP, 20 historical SHA deselect, **0 FAIL**, exit 0 (207.87s).
- Legacy CI: 272 PASS, 65 SKIP, **0 FAIL**, exit 0 (59.56s).
- V391 PDR test: 4 PASS, 0 FAIL.
- Original V380 JSON unchanged: 7 key output metrics exactly equal to pre-V392 version.
- Paired six 8-env x 200-step runs (3 seeds, both ACK policies): 185 optimizer updates/run, zero MAC overflow.
- GPU parity, long 20k-episode training and matured PDR: NOT TESTED.
