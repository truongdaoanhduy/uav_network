"""D1-08/D5-08: under masked refresh producers can borrow scratch without eager full-batch clone."""
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
PATHS=["research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py",
       "research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py",
       "scripts/gpu/one_hop_world_v365.py"]
@pytest.mark.parametrize("path",PATHS)
def test_only_mask_path_does_not_force_copy_true(path):
    s=(ROOT/path).read_text()
    assert "copy=(only_mask_u8 is None)" in s
