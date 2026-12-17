"""A restored episode must not recount cumulative network events."""
from types import SimpleNamespace

import torch

from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter
from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook


def hook(root,env):
    h=V419WandbTrainingHook(SimpleNamespace(checkpoint_dir=root,wandb_online=False),
        seed=44,start_step=0,device=torch.device('cpu'))
    h.attach(env,None,None)
    return h


def step(env,h):
    out=env.step(torch.zeros(2,6,5),torch.zeros(2,6,dtype=torch.uint8))
    h.observe(out[-1])


def test_partial_diagnostic_window_resumes_without_recounting_network_events(tmp_path):
    env=WarpOneHopZeroSyncAdapter(2,device='cpu',seed=44,horizon=4)
    env.reset(seed=44);h=hook(tmp_path/'original',env)
    step(env,h);step(env,h)
    world_state=env.state_dict();diagnostics=h.state_dict()
    restored=WarpOneHopZeroSyncAdapter(2,device='cpu',seed=44,horizon=4)
    restored.load_state_dict(world_state)
    other=hook(tmp_path/'restored',restored)
    other.load_state_dict(diagnostics)
    try:
        step(env,h);step(restored,other)
        expected=h.finish_window(torch.stack(h.extra_tensors()).tolist())
        actual=other.finish_window(torch.stack(other.extra_tensors()).tolist())
        assert expected==actual
    finally:h.close();other.close()
