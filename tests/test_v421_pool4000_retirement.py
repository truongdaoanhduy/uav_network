"""The retired backend must fail explicitly instead of silently aliasing a new budget."""
from types import SimpleNamespace
import pytest

def test_retired_8100_backend_is_rejected():
    from scripts.eval_pool4000.coordinator import pool_enabled
    with pytest.raises(ValueError,match='Unknown|retired'):
        pool_enabled(SimpleNamespace(eval_backend='pool8100',device='cuda:0'))
