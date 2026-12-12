# V379 — remove DSDV from the active Neighbor82 flow without losing source recovery

## Scope and immutable provenance

- Original **GitHub V377** branch: `experiment/v377-neighbor82-rf-ablation-20261210`, commit
  `6163ba6f98a53cfc0459bef093d83a3f430eef85`.
- Previous audited configuration manifest V378: commit `21688a0`.
- This isolated change: branch `refactor/v379-neighbor82-no-dsdv-active-20261210`.
- Historical DSDV 90/110 B experiments stay available; no Git history rewritten, no
  destructive checkout, no modifications to the frozen V336 scenario YAML.
- Source UavNetSim reference: https://github.com/Zihao-Felix-Zhou/UavNetSim ;
  pinned submodule SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.

## What was really removed from the Neighbor82 runtime

1. The V377 one-hop World now reports `routing_profile='neighbor82'`, not
   `'dsdv'`, while carrying the same `neighbor82_v377=True` packet-mode flag.
   Internal `route_mode=2` remains a **compatibility ABI for the existing MAC,
   source-replay, ACK, event engine and DS packet FIFOs**, *not* an assertion
   that distance-vector advertisements run.
2. Disable the otherwise useless **periodic DSDV route purge event timer**
   in Neighbor82. Entries remain invalidated when their 2-second per-peer
   expiry is exceeded in the Actor mask and receive logic. The **distinct
   waiting-list timer** is retained: it is part of DATA/ACK/FIFO processing.
3. Stop updating the obsolete `dsdv_last_nh` diagnostic field on receipt of
   Neighbor82 HELLO. Direct neighbor `route_hop`, `route_dist`, `route_seq` and
   `route_expiry` remain because they are the live Neighbor Table storage.
4. Historical DSDV code paths remain in the common `routing_v312.py` and
   test-only baseline 90/110 modes for reproducibility. They do **not** execute
   in the Neighbor82 branch. This is a protocol-path removal, **not a claimed
   physical deletion of all shared source and device memory**.

## What must NOT be deleted yet

- `dsdv_ctrl_*` is the *actual pending HELLO FIFO* used for 82-byte neighbor
  announcements despite the historical prefix. Deleting it breaks HELLO.
- `dsdv_purge_due[r + n_radio]` is reused for a source-compatible waiting-list
  poll. It must not be disabled as part of purging unused DSDV route updates.
- `route_hop`, `route_dist`, `route_seq`, `route_expiry` are reused by the
  Neighbor82 mask and TTL checks; deleting them breaks direct neighbor discovery.
- Source mode-2 MAC ACK and event engine are still in use; changing route_mode
  to a new integer without migrating all MAC/event branches breaks semantics.
- `HELLO82` 24-byte reference codec, HELLO sender position/velocity/timestamp,
  RF power actions, Actor90 and GCS MAX evidence must remain unchanged.

## HELLO timestamp versus Xue AoI

`network_peer_observation_v347.py` reads the **successfully decoded HELLO**
cache `hello_rx_at_us` and normalizes `(now - HELLO_tx_us)/ROUTE_TTL_US` for
all 5 peer age slots. The packet source is `mission_v89_hello_peer.py` plus
PHY/MAC event receive; the V377 reference codec describes the 4-byte sender
`timestamp_us` field. This is **neighbor-state freshness**, not the DS/AoI
freshness index of search evidence in Xue. Setting `ds_aoi_eta=0` in V377
has no reason to remove HELLO timestamps or peer Age.

## PHY and 40 m/s

Keep the 40 m/s flight cap and 8 m/s2 acceleration limit. The V377 PHY
holds gain constant during each 1-second MAC run; this is the simulation's
hold-position assumption, not a mandate to reduce flight speed. The
UavNetSim-style 100ms/1m dynamic channel refresh requires an independent
moving-PHY+HELLO/DATA power integration and tests. V330 is incompatible with
V377's learned-two-powers world as currently guarded; do not simply flip it.

## Exact source recovery from GitHub or local git

**Recover the entire V377 baseline safely into a *separate* directory:**

```bash
# From the current local repository; don't overwrite the active worktree.
git worktree add ../UAV_NETWORK_V377_RECOVERY \
  6163ba6f98a53cfc0459bef093d83a3f430eef85
```

If only GitHub remains and this local repository is gone:

```bash
git clone https://github.com/truongdaoanhduy/uav_network.git uav_network_restore
cd uav_network_restore
git fetch origin experiment/v377-neighbor82-rf-ablation-20261210
git checkout --detach 6163ba6f98a53cfc0459bef093d83a3f430eef85
```

**Recover one historical file without touching active code:**

```bash
git show 6163ba6:research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py \
  > /tmp/v377_original_routing_v312.py
```

The exact baseline branch is:
https://github.com/truongdaoanhduy/uav_network/tree/experiment/v377-neighbor82-rf-ablation-20261210

The full original `routing_v312.py`, `events_v67.py`, `mac_v67.py`,
`runtime_v67.py`, `reset_v67.py` and `state_v67.py` are in V377 commit
`6163ba6`. The V378 `effective_runtime_manifest_v378.py` first appears at
commit `21688a0`. Restore a compatible **set of files and their tests**, not
just one kernel into an unrelated runtime version.

**Git remote caution:** the Sandbox checkout's `origin` is a *local V376*
repository path, not the GitHub URL. Never run `git push origin` assuming it
will publish this new branch to GitHub. Historical GitHub V377 was verified
readable using the connected GitHub connector. No external push is implied by
this local commit.

## Verification and limitations

- 5 dedicated V379 tests (protocol name, no route purge, preserved waiting
  poll, legacy DSDV baseline, guard against mismatched flags, HELLO Age,
  zero invented multi-hop DSDV routes in a linear four-radio chain).
- 141 selected V365-V379 regression and protocol tests passed after reconnecting Sandbox (CPU only).
- Same seed, 2 environments x 8 steps: all preexisting exported fields and
  numbers matched the V378 run **exactly**; only the intentionally added
  effective runtime metadata differs. Not a GPU or 20k-episode result.
