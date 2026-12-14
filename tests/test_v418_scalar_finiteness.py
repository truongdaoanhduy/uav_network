"""Reject nonfinite YAML numbers at the typed loader boundary."""
import pytest
from zhang_xue.configuration.loader import _scalar

@pytest.mark.parametrize('expected',[None,1.0])
@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_numeric_scalar_is_rejected(expected,value):
    with pytest.raises(ValueError,match='finite'):
        _scalar(value,expected,'example')
