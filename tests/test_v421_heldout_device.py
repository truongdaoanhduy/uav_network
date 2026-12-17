"""Held-out evaluation must use a GPU selected by the pool CLI."""
from types import SimpleNamespace

import pytest
import torch

from scripts.eval_pool4000 import coordinator


@pytest.mark.parametrize('spec,device,expected', [('1', 'cuda:0', 'cuda:1'),
    ('1,0', 'cuda:0', 'cuda:1'), ('auto', 'cuda:1', 'cuda:0')])
def test_pool_test_uses_first_selected_visible_device(monkeypatch, spec, device, expected):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    args = SimpleNamespace(eval_backend='pool4000', device=device, gpu_devices=spec)
    assert coordinator.heldout_device(args) == expected


def test_sequential_test_keeps_explicit_device():
    args = SimpleNamespace(eval_backend='sequential', device='cpu', gpu_devices='1')
    assert coordinator.heldout_device(args) == 'cpu'


def test_pool_rejects_invisible_heldout_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    args = SimpleNamespace(eval_backend='pool4000', device='cuda:0', gpu_devices='1')
    with pytest.raises(ValueError, match='not visible'):
        coordinator.heldout_device(args)
