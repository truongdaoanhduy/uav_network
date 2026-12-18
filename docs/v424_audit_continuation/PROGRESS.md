# V424 continuation ledger
Branch: fix/v424-verified-runtime-20261218; extracted archive baseline d5f4225 (upstream 426fab1).
Ruling: Owner has already authorized implementation and selected scientific changes; proceed without asking them to reconfirm this plan.
Recovered frozen Vast study: /root/uav_v424_audit_20261218/source_xy_study; legacy training PID 3384; preserve source unchanged.
Recovered prior patches and RED/GREEN logs, but success claims require fresh verification.
Historical source files and CSVs already staged before this turn must not be silently unstaged or deleted.
Fresh checks: V420 scenario and immutable V419/V418/V417 ancestry PASS.
CPU dependency repair and full pytest job 36345446a036; V424 regression job 01020cd1a637.

Recovered source integrated without baseline mismatches into the real repository worktree:
 /home/aduy/Documents/NCKH/UAV_V424_AUDIT_VERIFIED_20261218
 branch fix/v424-audit-verified-20261218, original parent 426fab13575fc039a8b9b09e7195a3d503861360.
Fresh reviewer findings fixed:
 - Resume into new output directory failed: RED then GREEN.
 - Resuming old checkpoint could overwrite completed output: RED then GREEN; original tree byte hashes preserved.
 - Evaluation omitted evaluator/world identity: RED then GREEN; metadata now pins evaluator, physics source, effective params except seed/envs.
Additional verified fixes:
 - Large unknown-size JSON frame >64MiB and ignored trailing/multiple frames: 3 RED; relevant 12 GREEN.
 - V424 archive omitted Parquet view: RED; verified local retention and uploaded SHA256 manifest, 15 GREEN with ancestor tests.
 - Passive health counts and actor/BN probes: 3 RED ->3 GREEN, RNG/model state/BN mode invariant.
Whole-repository monolithic pytest exited137 (resource kill). First failure under a recovery invocation traced to omitted root in PYTHONPATH; exact historical test passes with corrected root+baseline-src path.
Full tests now run in fresh 160-node processes, job29c107eed590, /tmp/uav_v424_verified_20261218/cpu_shards/.
Current frozen Vast study remains unchanged and active. CUDA checkpoint resource checks:2pass; CUDA world teardown blocked by free-VRAM preflight, not counted pass.
Scientific rulings: do not classify ring eviction, BN stats hard-copy, eta0, fixed6 AoI denominator, closed-edge contact, or pre-Tanh0 as newly established bugs. Source/evidence matrix records all44 separately.

Owner decision18Dec2026: retain completed-DATA/missing-ACK failure accounting on blackout entry; do not implement D3-03 report proposal. V424 probe used1/used5 recorded with overflow0.

Final CPU verification coverage: 5201 unique nodes =4788PASS+413SKIP,0FAIL,0ERROR; additional308subtestsPASS.
33bounded test processes collected5198nodes; 2historical Git reads and1stale scratch manifest failure rechecked successfully in real worktree; final78nodes initially blocked by missing third-party PYTHONPATH rechecked71PASS/7SKIP;3new health testsPASS.
Focused current-worktree regression51PASS/4SKIP; diagnostics compatibility34PASS.
Latest gates: source manifests4996root/295research; scenario locks V420/V419/V418/V417PASS; project policy43changedfiles/0violations;34changedPythonfiles compile and <=500lines.
Final reviewer issues: all3fixed RED/GREEN. Additional logging changes independently checked for model/RNG/BN noninterference. No second review claimed.
Task1complete; Task2adjudication complete with explicit retained scientific choices and remaining optional diagnostics; Task3review corrections complete.
Task4quality comparison remains RUNNING on frozen Vast source, not a completion claim. Deliver a checkpoint package so ongoing computation and remaining work are reviewable.
