"""D5-01 staged test: three RF helpers should not pass 10.4 KB struct references."""
from pathlib import Path
import pytest

KERNELS = Path(__file__).resolve().parents[1] / "research/zhang_xue/src/zhang_xue/gpu/kernels"


def test_ack_and_frame_rf_helpers_use_narrow_array_parameters():
    ack=(KERNELS/"ack_rf_v383.py").read_text()
    frame=(KERNELS/"frame_rf_v383.py").read_text()
    assert "s: wp.ref[NetworkBuffersV67]" not in ack
    assert "s: wp.ref[NetworkBuffersV67]" not in frame
    assert "wp.array2d(dtype=wp.float32)" in ack
    assert "wp.array2d(dtype=wp.float32)" in frame
    assert "wp.array2d(dtype=wp.int8)" in frame
    count=sum(p.read_text().count("wp.ref[NetworkBuffersV67]") for p in KERNELS.glob("*.py"))
    assert count<=16, f"V411 verified ref budget is 16 (50 migrated), found {count}"
