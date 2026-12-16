"""Independent Verification & Test Suite for CodeGen A & B MARL Baselines.

Verifies all 5 contracts:
1. Strict FP32 & VRAM Estimator (~2.187 GiB for E=1024, T=977, N=6, obs=90, cont=4).
2. Ring Replay Boundary & Wrap-Around Exactness (bounded by F) (2.5 circular wraps, bitwise FP32).
3. CanonicalMATD3FP32 (shared/independent x continuous/hybrid Neighbor82, alive-masking,
   zero dead-agent actor grad, terminated vs truncated bootstrap, save/load).
4. CanonicalMASACFP32 (shared/independent x continuous/hybrid Neighbor82, LOG_STD bounds,
   BranchlessMaskedAdamFP32 exact zero drift on valid_count==1 even with warm momentum,
   alive-masking, terminated vs truncated bootstrap, save/load).
5. End-to-End Harness Smoke Test (`fast_train_eval_2xt4.py --self-test` for MATD3 & MASAC,
   plus verifying canonical classes are loaded rather than silent fallbacks).

Implementation is split into nearby support modules; test node IDs stay here.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baselines_clean._v420_baseline_tests_support import *
from baselines_clean._v420_baseline_tests_cases_1 import *
from baselines_clean._v420_baseline_tests_cases_2 import *
from baselines_clean._v420_baseline_tests_cases_3 import *

def main() -> int:
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("1. Strict FP32 & VRAM Estimator", test_1_strict_fp32_and_vram_estimator),
        ("2. Ring Replay Boundary & Wrap-Around Exactness (bounded by F)", test_2_lossless_ring_replay_wraparound_exactness),
        ("3. CanonicalMATD3FP32 (4 modes + contracts)", test_3_canonical_matd3),
        ("4. CanonicalMASACFP32 (4 modes + contracts)", test_4_canonical_masac),
        ("5. End-to-End Harness Smoke Test", test_5_end_to_end_harness_smoke),
    ]
    passed = 0
    failed = 0
    for name, fn in tests:
        print(f"=== Running: {name} ===")
        try:
            fn()
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"  [FAIL] {name}: {exc}")
            traceback.print_exc()
    print(f"\nSUMMARY: {passed}/{len(tests)} passed, {failed} failed.")
    return 0 if failed == 0 else 1

if __name__=="__main__":raise SystemExit(main())
