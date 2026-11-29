"""V165 experiment-only capture opt-in contract: default freeze remains off."""
import inspect
import pytest
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67


def test_capture_default_off():
    params=GPUWorldV79Params()
    assert params.enable_strongest_capture is False
    params.validate()
    assert inspect.signature(WarpCompressedRadioNetworkV67).parameters["enable_strongest_capture"].default is False


def test_capture_explicit_on_supported_without_new_actor_action():
    params=GPUWorldV79Params(enable_strongest_capture=True)
    params.validate()
    assert params.enable_strongest_capture is True


@pytest.mark.parametrize("value",[1,0,"true",None,3.0])
def test_capture_failclosed_boolean_flag(value):
    with pytest.raises(ValueError,match="enable_strongest_capture"):
        GPUWorldV79Params(enable_strongest_capture=value).validate()
