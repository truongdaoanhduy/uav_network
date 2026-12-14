"""Incompatible GPU RNG topology must fail before mutating restart state."""
from types import SimpleNamespace
import pytest
import torch
import warp as wp
from scripts.gpu import one_hop_checkpoint_v383 as checkpoint


class Replay:
    def state_dict(self):
        return {'value': torch.tensor([17])}

    def load_state_dict(self, state):
        self.loaded = state


def _fixture(tmp_path):
    world = SimpleNamespace(device='cpu', buffers={
        'battery': wp.full((1, 1), 123., dtype=wp.float32, device='cpu')},
        network=SimpleNamespace(data={}))
    model = SimpleNamespace(device=torch.device('cpu'), updates=7,
        actor_opt=[], critic_opt=[])
    for name in checkpoint.MODULES:
        setattr(model, name, torch.nn.Linear(1, 1))
    replay = Replay()
    path = tmp_path/'checkpoint.pt'
    contract = {'test': 'same-contract'}
    checkpoint.save_one_hop_checkpoint(path, world, model, replay, contract, {'step': 9})
    return path, world, model, replay, contract


@pytest.mark.parametrize('available,count,saved_count', [(False, 0, 1), (True, 1, 2)])
def test_rng_topology_mismatch_is_rejected_before_any_restore(
        tmp_path, monkeypatch, available, count, saved_count):
    path, world, model, replay, contract = _fixture(tmp_path)
    saved = torch.load(path, weights_only=True)
    saved['cuda_rng'] = [torch.zeros(32, dtype=torch.uint8)] * saved_count
    saved['world']['buffers/battery'].fill_(999.)
    saved['model']['updates'] = 999
    torch.save(saved, path)
    before = torch.random.get_rng_state().clone()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: available)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: count)
    calls = []
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda x: calls.append(x))
    with pytest.raises(ValueError, match='CUDA RNG.*topology'):
        checkpoint.restore_one_hop_checkpoint(path, world, model, replay, contract)
    assert calls == []
    assert model.updates == 7
    assert not hasattr(replay, 'loaded')
    assert float(world.buffers['battery'].numpy()[0, 0]) == 123.
    assert torch.equal(before, torch.random.get_rng_state())


def test_cpu_checkpoint_still_restores_without_cuda(tmp_path):
    path, world, model, replay, contract = _fixture(tmp_path)
    world.buffers['battery'].fill_(0.)
    model.updates = 8
    assert checkpoint.restore_one_hop_checkpoint(path, world, model, replay,
        contract) == {'step': 9}
    assert model.updates == 7
    assert float(world.buffers['battery'].numpy()[0, 0]) == 123.
