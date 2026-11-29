# V156: V103 canonical episode limit is 900 steps

This is the **verified full ZIP release** from source commit
`982786c7eb76d334d91fa9f32d3b781348a2dab5`.

- Full tracked source, V127/V136 historical JSON evidence, new CPU 4×900 and GPU 8×900 logs, full pytest output, legacy GPU audit provenance and detailed root-cause reports are inside the ZIP.
- V156 fixes the V151 launcher and runner defaults: user-facing `--episode-steps` is read from the V103 scenario YAML (900), not silently changed to 1000.
- 875 pytest pass, 0 fail, 34 skip, 202 subtests pass.
- Cold-extract: all ZIP member SHA256 checks pass, 649 source manifest hashes pass, 142 research checksums pass, policy pass, 32 targeted tests pass.
- The live V151 Vast MASAC H1000 run is **unchanged** and scientifically separate from V103 H900.
- Full CPU–Warp packet/event parity, upstream UavNetSim identity and 34 skipped device tests remain explicitly limited.

See the sibling Vietnamese report and verification summary.
