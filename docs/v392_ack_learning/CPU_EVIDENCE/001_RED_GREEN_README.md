# V392 ACK learning CPU verification files

- 001_red.log: before V392 action/replay/world code existed, four intentional RED failures.
- 004_green_attempt.log: after implementing actor/PHY, four GREEN passes.
- 005_targeted.log: 43 PASS existing and new targeted tests.
- 006_phy_energy.log: 3 PASS real ACK PHY power, frozen sidecar, energy ledger.
- 008_energy_failure_diag.log: real 4-environment/40-step learned run failed at step 11 because ACK energy accumulator was not zeroed at start of each mission second.
- 009_energy_fix_verification.log: same long learned run completes after accumulator reset fix.
- 011_resume.log: 2 PASS exact 5D ACK checkpoint-resume and incompatible fixed arm rejection.
- 012_ack_receiver.log: 2 PASS receiver-owned physical ACK and E2E main-frame ACK.
- 010_paired.log: six 4-env ×40-step runs across seeds 44,45,46, both arms.
- 013_long_paired.log: six 8-env ×200-step runs across seeds 44,45,46, both arms.
- 014_full_cpu.log/.xml and 015_legacy_ci_cpu.log/.xml: populated after broad CPU gates; only claim their PASS when verified via exit code.
