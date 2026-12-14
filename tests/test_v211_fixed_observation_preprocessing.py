import hashlib
from pathlib import Path
import pytest
import torch
from scripts.gpu.v211_observation_preprocess import transform,inverse,MODES
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('mode',MODES)
def test_fixed_transform_invertibility_shape_masks_no_mutation(mode):
    torch.manual_seed(44)
    x=torch.rand(4,6,553,dtype=torch.float32)
    before=x.clone()
    result=transform(x,mode)
    assert result.shape==(4,6,553)
    assert torch.equal(x,before)
    assert torch.allclose(inverse(result,mode),x,atol=1e-7)
    assert torch.equal(result[...,549:553],x[...,549:553])
    assert torch.equal(result[...,514:549],x[...,514:549])
    assert torch.equal(result[...,:14],x[...,:14])


def test_true_initial_map_values_and_affine_hypothesis():
    x=torch.zeros(1,6,553,dtype=torch.float32)
    x[...,214:414]=1.
    x[...,414]=1.
    naive=transform(x,'map_affine')
    ref=transform(x,'reference_center')
    assert float(naive[...,14:514].norm(dim=-1).mean())==pytest.approx(500**.5,rel=1e-6)
    assert float(ref[...,14:514].norm(dim=-1).mean())==pytest.approx(1.,rel=1e-6)
    assert torch.count_nonzero(ref[...,14:414])==0
    assert not torch.equal(naive,ref)






def test_invalid_mode_fails_closed():
    with pytest.raises(ValueError):transform(torch.zeros(6,553),'adaptive_rms')
    with pytest.raises(ValueError):transform(torch.zeros(6,552),'raw')
