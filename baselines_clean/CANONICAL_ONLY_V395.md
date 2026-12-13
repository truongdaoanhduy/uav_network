# V395 production learner policy

The only supported learners are **CanonicalMATD3FP32** (`matd3`) and
**CanonicalMASACFP32** (`masac`). Optional experimental learners were removed
from production modules, imports, CLI, trainer builder and relevant tests.

These removals do not alter the 72-issue audit counts: 7 issue IDs (5 unique
root causes) are CPU-fixed in the accompanying partial audit. GPU acceptance
is still blocked by Clore connector availability.

Older `audit/` and `docs/` evidence may mention removed historical algorithms,
but these records are not importable Python implementations or CLI options.

Obsolete four-learner audit verifier scripts were deleted because their expected
CLI choices no longer exist; original test evidence remains archived.
