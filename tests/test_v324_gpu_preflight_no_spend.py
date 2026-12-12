"""GPU handoff must be fail-closed and must not spend cloud GPU money."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import pytest
import torch

def test_v324_final_cuda_handoff_never_runs_when_cuda_not_available(monkeypatch):
    path=Path(__file__).resolve().parents[1]/'scripts/gpu/audit_v324_gpu_final.py'
    spec=spec_from_file_location('v324_gpu_handoff_no_gpu',path)
    module=module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='NO_GPU'):
        module.preflight()
    assert set(module.PARITY).issuperset({
        'tests/test_v324_randomized_source_channel_cca.py',
        'tests/test_v324_randomized_source_multi_ack_sinr.py',
        'tests/test_v324_source_phy_ack_capacity.py',
        'tests/test_v324_source_frozen_backoff_50seeds.py',
    })
