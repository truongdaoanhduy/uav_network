"""Weights transfer preserves learner clocks; CUDA preflight stays CPU staged."""
import copy
import pytest
import torch
from tests.test_v423_batchnorm_models import make, batch


@pytest.mark.parametrize("algo", ["matd3", "masac"])
def test_weights_only_transfer_preserves_update_schedule(tmp_path, algo):
    source = make(algo)
    source.update(batch())
    path = tmp_path / "learner.pt"
    source.save(path)
    destination = make(algo)
    for _ in range(4):
        destination.update(batch())
    counter = destination.update_steps
    destination.load(path, load_optimizers=False)
    assert destination.update_steps == counter


@pytest.mark.parametrize("algo", ["matd3", "masac"])
def test_cuda_checkpoint_load_does_not_clone_a_second_gpu_learner(tmp_path, algo):
    if not torch.cuda.is_available():
        pytest.skip("requires Vast CUDA")
    from baselines_clean.models_v423 import build_model_v423
    model = build_model_v423(algo, num_agents=2, obs_dim=12, cont_dim=2,
        disc_dim=0, hidden_dims=(256, 256), device="cuda:0")
    data = {k: v.cuda() for k, v in batch().items()}
    model.update(data)
    model.update(data)
    path = tmp_path / "gpu.pt"
    model.save(path)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    def tensor_bytes(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(tensor_bytes(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return sum(tensor_bytes(v) for v in value)
        return 0
    checkpoint_bytes = tensor_bytes(payload)
    del payload
    del data
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model.load(path)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    # Replacing optimizer moments can temporarily coexist with their old copy;
    # loading the payload AND a full validation learner on CUDA exceeds this.
    assert extra < 0.75 * checkpoint_bytes, (extra, checkpoint_bytes, before)
