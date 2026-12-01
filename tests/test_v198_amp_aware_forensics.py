"""Targeted regression: tolerate only proven GradScaler backoff, not FP32 NaN."""
from __future__ import annotations
from types import SimpleNamespace
import torch
import pytest
from scripts.gpu.v198_amp_aware_forensics import gradient_metrics_amp_aware

class FakeScaler:
    def __init__(self,value):self.value=value
    def get_scale(self):return self.value

def fake_model(value,prior,after,*,amp=True):
    net=torch.nn.Linear(1,1,bias=False)
    net.weight.grad=torch.tensor([[value]],dtype=torch.float32)
    a=SimpleNamespace(critics_q1=[net],critics_q2=[],actors=[],
        _v198_forensics_prior_scale=prior)
    if amp:a._v196_grad_scaler=FakeScaler(after)
    return a

def test_finite_amp_stays_normal():
    a=fake_model(3.,65536.,65536.)
    m=gradient_metrics_amp_aware(a,actor_updated=False)
    assert m['critic_grad_norm_l2']==pytest.approx(3.)
    assert m['amp_gradscaler_backoff']==0
    assert m['amp_raw_grad_nonfinite_with_backoff']==0

def test_expected_loss_scale_backoff_keeps_explicit_warning():
    a=fake_model(float('inf'),65536.,32768.)
    m=gradient_metrics_amp_aware(a,actor_updated=False)
    assert m['amp_gradscaler_backoff']==1
    assert m['amp_raw_grad_nonfinite_with_backoff']==1
    assert 'critic_grad_norm_l2' not in m
    assert a._v198_forensics_prior_scale==32768.

def test_amp_nonfinite_without_scale_backoff_fails_closed():
    a=fake_model(float('nan'),65536.,65536.)
    with pytest.raises(FloatingPointError,match='nonfinite optimizer gradient norm'):
        gradient_metrics_amp_aware(a,actor_updated=False)

def test_fp32_nonfinite_still_fails_closed():
    a=fake_model(float('inf'),65536.,32768.,amp=False)
    with pytest.raises(FloatingPointError,match='nonfinite optimizer gradient norm'):
        gradient_metrics_amp_aware(a,actor_updated=False)
