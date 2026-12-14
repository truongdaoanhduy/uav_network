"""RED/GREEN: NEW-E-02..05 Warp stream, inference tensors, seeded reset.

CPU tests prove real state transitions; CUDA stream-race still needs Clore.
"""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter, evaluate_vectorized,
)


def new_env():
    return WarpOneHopZeroSyncAdapter(
        num_envs=1, seed=44, device="cpu", horizon=8,
        learned_ack_power_v392=True, compact_obs=True, strict_host_checks=False,
    )


def _step(env, auto_reset=True):
    cont=torch.zeros((1,6,5),dtype=torch.float32)
    disc=torch.zeros((1,6),dtype=torch.uint8)
    return env.step(cont, disc, auto_reset=auto_reset)


def test_e03_inference_mode_does_not_poison_mutable_adapter_state():
    env=new_env()
    with torch.inference_mode():
        env.reset(seed=44)
        _step(env,auto_reset=True)
        _step(env,auto_reset=False)
    for attr in ("_prev_retry","prior_hello","prior_data","prior_ack"):
        value=getattr(env,attr)
        assert not value.is_inference(), attr
    # This used to throw RuntimeError on .fill_ outside InferenceMode.
    env.reset(seed=44)
    _step(env)
    state=env.state_dict()
    env.load_state_dict(state)
    torch.testing.assert_close(env.prior_hello,state["prior_hello"],rtol=0,atol=0)


def test_e03_constructing_adapter_inside_inference_mode_still_keeps_mutable_state():
    with torch.inference_mode():
        env=new_env()
    for attr in ("_prev_retry","prior_hello","prior_data","prior_ack"):
        assert not getattr(env,attr).is_inference(),attr
    env.reset(seed=44)


def test_e02_terminal_pdr_read_requires_adapter_warp_scope(monkeypatch):
    env=new_env()
    original_scope=env._warp_scope
    depth=[0]

    @contextmanager
    def trace_scope():
        with original_scope():
            depth[0]+=1
            try:
                yield
            finally:
                depth[0]-=1

    monkeypatch.setattr(env,"_warp_scope",trace_scope)
    from scripts.gpu import one_hop_metrics_v387 as metrics
    original=metrics.accumulate_neighbor82_completed_v387

    def guarded(network,completed):
        assert depth[0]>0,"NEW-E-02: terminal PDR read outside Warp CUDA stream scope"
        return original(network,completed)

    monkeypatch.setattr(metrics,"accumulate_neighbor82_completed_v387",guarded)

    class Silent:
        def act(self,obs,explore=False):
            return torch.zeros((1,6,5),dtype=torch.float32),torch.zeros((1,6),dtype=torch.uint8)

    result=evaluate_vectorized(Silent(),env,horizon=8,seed=44)
    assert "eval_matured_pdr_pct" in result
    assert depth[0]==0


def test_e04_explicit_seed_reset_matches_fresh_lifetime_counters_and_scratch():
    env=new_env()
    ref=new_env()
    env.reset(seed=44)
    ref.reset(seed=44)
    _step(env,auto_reset=False)

    stale_net=("v313_completed_episodes","v313_gcs_received_total",
               "v329_gcs_requested_total","v383_control_enqueued_total",
               "now","mission_epoch_us")
    stale_buf=("step_radio_req_j","step_listen_req_j")
    for name in stale_net:
        env.world.network.data[name].fill_(700)
    for name in stale_buf:
        env.world.buffers[name].fill_(700.)
    env.world.network._dest_buf.fill_(8)
    # Same seed must be a fresh logical run, including non-observation metrics.
    env.reset(seed=44)
    for name in stale_net:
        np.testing.assert_array_equal(
            env.world.network.data[name].numpy(),
            ref.world.network.data[name].numpy(),err_msg=name)
    for name in stale_buf:
        np.testing.assert_array_equal(
            env.world.buffers[name].numpy(),
            ref.world.buffers[name].numpy(),err_msg=name)
    np.testing.assert_array_equal(
        env.world.network._dest_buf.numpy(),ref.world.network._dest_buf.numpy())
    np.testing.assert_array_equal(
        env.world.buffers["episode_id"].numpy(),ref.world.buffers["episode_id"].numpy())


def test_e05_nested_warp_scopes_use_single_scoped_stream_and_switch_on_change(monkeypatch):
    env=new_env()
    env._wp_stream=object()  # CPU-only instrumentation of CUDA branch
    mock_stream=SimpleNamespace(cuda_stream=12345,wait_stream=lambda previous: None)
    counters={"wrapped":0,"imported":0}

    class FakeScope:
        def __init__(self,*a,**kw):
            counters["wrapped"]+=1
        def __enter__(self):
            return self
        def __exit__(self,*args):
            return False

    def import_stream(stream):
        counters["imported"]+=1
        return SimpleNamespace(ptr=int(stream.cuda_stream))

    monkeypatch.setattr(torch.cuda,"current_stream",lambda *args,**kw:mock_stream)
    monkeypatch.setattr(env.wp,"ScopedStream",FakeScope)
    monkeypatch.setattr(env.wp,"stream_from_torch",import_stream)

    with env._warp_scope():
        with env._warp_scope():
            with env._warp_scope():
                pass
    assert counters["wrapped"]==1,counters
    assert counters["imported"]<=1,counters
    assert env._warp_scope_depth==0

    mock_stream.cuda_stream=54321
    with env._warp_scope():
        pass
    assert counters["wrapped"]==2,counters
    assert counters["imported"]==2,counters
    assert env._warp_scope_depth==0
