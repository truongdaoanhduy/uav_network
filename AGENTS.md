# Cleanup branch contract

- Scope: **cleanup/v259-minimal-readable-20261205 only**. Never update or
  merge to `main` or the `experiment/*` branches without a separate request.
- Active mission: V254 rooftop (6 UAVs, 40 targets, 20 buildings,
  7 blackout zones); V255 MATD3 hidden-BN is opt-in.
- Preserve scientific algorithms, physics, DS belief, RF/MAC, routing,
  reward, trajectory and safety semantics. Do not modify source merely
  to make a cleanup test pass.
- Keep the active GPU runner and import dependencies, as well as
  focused tests of the actual V254/V255 behavior.
- Historical files remain on the immutable V258 commit and the original
  research branches. Do not invent or copy unverified GPU results.
- Pinned runtime dependencies only. Do not track checkpoints, images,
  logs or raw experiment outputs; write to ignored `outputs/`.
- Keep source under 500 lines/file and check source manifests, tests,
  CLI and YAML before publishing this branch.
