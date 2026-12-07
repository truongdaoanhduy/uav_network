"""V326 CPU-only regression for honest GPU handoff.

The CUDA runner must fail when pytest only executed CPU and skipped CUDA.
This test never requests or emulates a GPU; it verifies the evidence parser.
"""
from __future__ import annotations

import pytest

from scripts.gpu.audit_v324_gpu_final import (
    PARITY,
    assert_cuda_parity_executed,
)
from scripts.gpu.audit_v326_gpu_final import EXTRA_TESTS


def _cuda_paths() -> list[str]:
    from scripts.gpu.audit_v324_gpu_final import ROOT
    return [
        p for p in PARITY + EXTRA_TESTS
        if "cuda:0" in (ROOT / p).read_text()
    ]


def test_cpu_only_summary_is_not_false_gpu_parity():
    with pytest.raises(RuntimeError, match="CUDA_PARITY_NOT_PROVEN"):
        assert_cuda_parity_executed("271 passed, 57 skipped", PARITY + EXTRA_TESTS)


def test_all_cuda_module_proven_and_fail_closed_on_one_skip():
    needed=_cuda_paths()
    assert len(needed)>=10
    good=[
        f"{p}::test_source_oracle[cuda:0] PASSED [ 50%]"
        for p in needed
    ]
    evidence=assert_cuda_parity_executed("\n".join(good), PARITY + EXTRA_TESTS)
    assert evidence["passed_cuda_module_count"]==len(needed)
    for i,p in enumerate(needed):
        skipped=good[:]
        skipped[i]=skipped[i].replace("PASSED","SKIPPED")
        with pytest.raises(RuntimeError,match="CUDA_PARITY_NOT_PROVEN"):
            assert_cuda_parity_executed("\n".join(skipped),PARITY+EXTRA_TESTS)
    for i in range(len(needed)):
        missing=good[:i]+good[i+1:]
        with pytest.raises(RuntimeError,match="CUDA_PARITY_NOT_PROVEN"):
            assert_cuda_parity_executed("\n".join(missing),PARITY+EXTRA_TESTS)


def test_cuda_false_claims_and_missing_arity_fail_closed():
    with pytest.raises(RuntimeError,match="CUDA_PARITY_NOT_PROVEN"):
        assert_cuda_parity_executed("test cases were passed", PARITY)
    with pytest.raises(RuntimeError,match="CUDA_PARITY_NOT_PROVEN"):
        assert_cuda_parity_executed("tests/test_v323_packet_channel_lifecycle.py::test_x[cuda:0] SKIPPED", PARITY)
    # CPU-only tests have no GPU parametrization. They cannot substitute
    # for the required separately labelled CUDA-source test modules.
    assert not any("cuda:0" in p for p in (
        "tests/test_v325_source_network_components.py",
        "tests/test_v326_network_source_layout_accounting.py",
    ))


def test_no_gpu_preflight_does_not_allocate_or_create_result(tmp_path):
    import torch
    import warp as wp
    if torch.cuda.is_available() and wp.is_cuda_available():
        pytest.skip("No-GPU guard must never trigger an actual GPU run")
    import os
    import subprocess
    import sys
    from scripts.gpu.audit_v324_gpu_final import ROOT
    out=tmp_path / "no_gpu_must_not_create"
    env={**os.environ,"PYTHONPATH":f"{ROOT}:{ROOT/'research/zhang_xue/src'}"}
    proc=subprocess.run([
        sys.executable,str(ROOT/"scripts/gpu/audit_v326_gpu_final.py"),
        "--output-dir",str(out),"--smoke",
    ],env=env,capture_output=True,text=True,timeout=20)
    # The host's current GPU availability decides expected outcome.
    import torch
    import warp as wp
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        assert proc.returncode != 0
        assert "NO_GPU" in proc.stderr
        assert not out.exists()
    else:
        # Do not force any GPU compute in this CPU unit test on a GPU host.
        # This code path is forbidden here: a GPU CUDA fullflow would start.
        # The CPU-only gate runs only when the device is absent.
        pass
