"""V216 opt-in IsaacLab/Gymnasium-style per-feature range scaling invariants."""
import math,pytest,torch
from scripts.gpu.v211_observation_preprocess import MODES,SUPPORTED_MODES,transform,inverse

@pytest.mark.parametrize("mode",["semantic_minmax","semantic_centered"])
def test_exact_inverse_float32(mode):
    torch.manual_seed(44)
    inp=torch.rand(23,6,553,dtype=torch.float32)
    inp[...,2:4]=torch.rand(23,6,2)*2-1
    inp[...,7:9]=torch.rand(23,6,2)*2-1
    inp[...,9]=(torch.rand(23,6)>.4).float()
    inp[...,549]=torch.rand(23,6)*math.sqrt(2)
    inp[...,549:553]=(torch.rand(23,6,4)>.4).float()
    for k in range(5):
        p=514+7*k
        inp[...,p:p+2]=torch.rand(23,6,2)*2-1
        inp[...,p+2:p+4]=torch.rand(23,6,2)*4-2
        inp[...,p+4]=(torch.rand(23,6)>.5).float()
        inp[...,p+6]=torch.rand(23,6)*math.sqrt(2)
    z=transform(inp,mode)
    assert z.dtype==torch.float32 and z.shape==inp.shape
    assert z.min() >=-1.000001 and z.max()<=1.000001
    recovered=inverse(z,mode)
    torch.testing.assert_close(recovered,inp,atol=3e-7,rtol=2e-6)


@pytest.mark.parametrize("mode",["semantic_minmax","semantic_centered"])
def test_preserve_mask_and_sparse_binary_semantics(mode):
    torch.manual_seed(7)
    inp=torch.zeros(10,6,553,dtype=torch.float32)
    inp[...,214:414]=1
    inp[...,414]=1
    inp[...,4]=1
    inp[...,9]=1
    inp[...,549]=math.sqrt(2)
    for k in range(5):
        inp[...,514+7*k+5]=1
        inp[...,514+7*k+6]=1
    z=transform(inp,mode)
    assert torch.equal(z[...,550:553],inp[...,550:553])
    assert torch.equal(z[...,414:514],inp[...,414:514])
    for k in range(5):
        assert torch.equal(z[...,514+7*k+4],inp[...,514+7*k+4])
    assert torch.equal(z[...,9],inp[...,9])
    assert torch.equal(z[...,549],torch.ones_like(z[...,549]))
    if mode=="semantic_centered":
        assert torch.all(z[...,214:414]==0)
        assert torch.all(z[...,14:214]==0)
    else:
        assert torch.all(z[...,214:414]==1)
        assert torch.all(z[...,14:214]==-1)
    assert torch.equal(transform(inp,"raw"),inp)


def test_original_v211_remains_stable_and_modes_opt_in():
    x=torch.zeros(2,553,dtype=torch.float32)
    x[:,214:414]=1
    assert transform(x,'raw') is x
    assert torch.equal(transform(x,'map_affine')[...,14:514],x[...,14:514]*2-1)
    assert torch.equal(transform(x,'reference_center')[...,214:414],x[...,214:414]-1)
    assert MODES==('raw','map_affine','reference_center')  # historical V211 test set untouched
    assert all(k in SUPPORTED_MODES for k in ('raw','map_affine','reference_center','semantic_minmax','semantic_centered'))


def test_invalid_mode_and_shape_fail_closed():
    with pytest.raises(ValueError):transform(torch.zeros(6,552),"semantic_minmax")
    with pytest.raises(ValueError):transform(torch.zeros(6,553).half(),"semantic_minmax")
    with pytest.raises(ValueError):transform(torch.zeros(6,553),"bogus")

@pytest.mark.parametrize('mode',['semantic_minmax','semantic_centered'])
def test_REAL_actor_adapter_553_abi_distance_is_549_not_9(mode):
    from zhang_xue.learners.actor_adapter import (
        ALIVE_FEATURE_INDEX,SOURCE_SOC_INDEX,RAW_DIM_V2,encode_actor_input_torch)
    assert (ALIVE_FEATURE_INDEX,SOURCE_SOC_INDEX,RAW_DIM_V2)==(9,4,549)
    raw=torch.zeros((2,6,549),dtype=torch.float32)
    raw[...,9]=math.sqrt(2)
    raw[...,4]=1.0
    route_mask=torch.tensor([1.,0.,1.]).expand(2,6,3).clone()
    encoded=encode_actor_input_torch(raw,route_mask)
    assert encoded.shape==(2,6,553)
    assert torch.all(encoded[...,9]==1)
    torch.testing.assert_close(encoded[...,549],torch.full((2,6),math.sqrt(2)),atol=0,rtol=0)
    out=transform(encoded,mode)
    assert torch.all(out[...,9]==1)  # alive stays a true Boolean flag
    torch.testing.assert_close(out[...,549],torch.ones_like(out[...,549]),atol=2e-7,rtol=0)
    assert torch.equal(out[...,550:553],route_mask)
