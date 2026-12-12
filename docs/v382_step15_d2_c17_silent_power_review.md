# V382 Step15 — D2-C17: SILENT destination does not imply setting P_DATA to numeric zero

**Audit claim:** The categorical `SILENT` selection leaves `P_DATA` continuous output nonzero, allegedly requiring it to be forced to zero for physical consistency.

**Result: REVIEWED, NO SOURCE PATCH.** The reported representation behavior is true, but the proposed fix is not justified by PHY semantics. In V379/382 the Actor chooses 8-way destination, while `P_DATA` is a separate setting for the radio's DATA frames. The `SILENT` recipient suppresses a *new* application DATA request, not necessarily pre-existing queued/retrying MAC DATA from earlier decisions. The `step_radio_power` interface installs the power knob independently of the current recipient before the MAC event window. The normalized continuous value `0` also represents **262.5 mW**, not RF OFF; blindly clamping continuous `P_DATA` to zero would therefore be numerically wrong.

**Executable evidence:** `tests/test_v382_step15_d2_c17_silent_data_power_semantics.py` passed 2 CPU tests. With recipient mask allowing only SILENT the Actor selects category zero while maintaining a finite 4D action. Two fresh same-seed Neighbor82 worlds select SILENT with P_DATA=25mW versus 100mW; both produce **zero new DATA airtime** and **zero GCS offers** on the first empty-queue step, while retaining their distinct RF settings. This does not prove an already-queued packet retransmits during SILENT: that remains an independent MAC test.

**Why not patch?** Disabling the DATA radio control whenever the new recipient action is SILENT could undermine pending DATA retries. The more legitimate RL hypothesis is whether the critic's continuous DATA dimension should be canonicalized on truly empty queues. That requires an observation of pending queue state plus paired-seed counterfactual CTDE tests to avoid oracle leakage and policy mismatch. The current report alone is insufficient to justify changing policy tensors/replay ABI or world MAC behavior.

**Status:** `REVIEWED_NO_PATCH` (not `FALSE_POSITIVE` and not `RED_GREEN_FIXED`). All P0 labels do not imply an executable failure in active Neighbor82. Parent: `f0d9858`.
