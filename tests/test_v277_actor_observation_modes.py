"""Regression tests for optional local-observation reduction, not a new sensor oracle."""
import numpy as np
import pytest
import torch
from zhang_xue.learners.actor_adapter import (
    encode_actor_input_torch, encode_actor_observation_v277,
    actor_observation_dim_v277,
)


def _fixture():
    raw = torch.arange(2*6*549, dtype=torch.float32).reshape(2,6,549) / 10000
    raw[...,4] = 1.0
    mask = torch.zeros((2,6,3),dtype=torch.float32)
    mask[...,0] = 1.0
    mask[...,1] = 1.0
    return raw,mask


def test_full_mode_unchanged_553_and_lean_exact_353():
    raw,mask=_fixture()
    full=encode_actor_input_torch(raw,mask)
    assert full.shape == (2,6,553)
    assert torch.equal(encode_actor_observation_v277(raw,mask,'full553'),full)
    lean=encode_actor_observation_v277(raw,mask,'ds_lean353')
    expected=torch.cat([full[...,:314],full[...,514:]],dim=-1)
    assert lean.shape==(2,6,353)
    assert torch.equal(lean,expected)
    # Network policy must retain alive index=9, GCS route index=10 and 3 action-mask bits.
    assert torch.equal(lean[...,9],full[...,9])
    assert torch.equal(lean[...,10],full[...,10])
    assert torch.equal(lean[...,-3:],full[...,-3:])
    # DS target/empty/unknown map stays intact, 100-cell age+location maps omitted.
    assert torch.equal(lean[...,14:314],full[...,14:314])
    # Source observations must not be changed or reinterpreted.
    assert raw.shape[-1]==549


def test_numpy_torch_parity_and_dimensions():
    raw,mask=_fixture()
    want=encode_actor_observation_v277(raw,mask,'ds_lean353').numpy()
    actual=encode_actor_observation_v277(raw.numpy(),mask.numpy(),'ds_lean353')
    assert isinstance(actual,np.ndarray)
    np.testing.assert_array_equal(want,actual)
    assert actor_observation_dim_v277(549,'ds_lean353')==353
    assert actor_observation_dim_v277(549,'full553')==553
    assert actor_observation_dim_v277(514,'full553',7)==522


def test_leans_fail_closed_on_other_raw_schema():
    raw,mask=_fixture()
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw[...,:514],mask,'ds_lean353')
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw,mask,'typo')
    with pytest.raises(ValueError):
        actor_observation_dim_v277(514,'ds_lean353')
