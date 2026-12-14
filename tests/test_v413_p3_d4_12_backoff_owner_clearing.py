"""D4-12: decoupled ACK and retry-exhaustion must release backoff owner PID."""
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1] / "research/zhang_xue/src/zhang_xue/gpu/kernels"
SITES={
    "event_phases_v395.py": ("nv_0.frozen[e,r]=wp.uint8(0)", "nv_0.backoff_rem[e,r]=0", "nv_0.backoff_rem[e,r+dims.n_radio]=0"),
    "event_finish_v383.py": ("s.frozen[e, nh] = wp.uint8(0)", "s.backoff_rem[e, nh] = 0", "s.backoff_rem[e, nh + dims.n_radio] = 0"),
    "event_queue_v383.py": ("nv_0.frozen[e, rx] = wp.uint8(0)", "nv_0.backoff_rem[e, rx] = 0", "nv_0.backoff_rem[e, rx + dims.n_radio] = 0"),
}

@pytest.mark.parametrize("file", list(SITES))
def test_ack_or_exhaustion_releases_backoff_owner(file):
    s=(ROOT/file).read_text()
    # Array-view names are an ABI detail; preserve the same owner-clear guard.
    import re
    s=re.sub(r"\bnv_\d+\.", "s.", s)
    anchor,remaining,owner=(re.sub(r"\bnv_\d+\.", "s.", v) for v in SITES[file])
    start=s.index(anchor)
    assert remaining in s[start:start+180],file
    assert owner in s[start:start+240],file
