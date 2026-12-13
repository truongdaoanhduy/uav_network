"""Clore-only CUDA acceptance for V398 E02-E05, B03, A02.

Do not count CPU SKIP as GPU verification. Run on a real NVIDIA GPU after
the same CPU regression suite succeeds.
"""
import pytest
import torch
import warp as wp

from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter, evaluate_vectorized,
)

pytestmark=pytest.mark.skipif(
    not (torch.cuda.is_available() and wp.is_cuda_available()),
    reason="Real NVIDIA GPU on Clore required; CPU skip is not verification",
)


class Silent:
    def act(self, obs, explore=False):
        e,n,_=obs.shape
        return (
            torch.zeros((e,n,5),device=obs.device,dtype=torch.float32),
            torch.zeros((e,n),device=obs.device,dtype=torch.uint8),
        )


def _run_on_stream(stream):
    with torch.cuda.stream(stream):
        env=WarpOneHopZeroSyncAdapter(
            num_envs=2,seed=44,device="cuda:0",horizon=8,
            learned_ack_power_v392=True,strict_host_checks=False,
        )
        result=evaluate_vectorized(Silent(),env,horizon=8,seed=44)
        for attr in ("_prev_retry","prior_hello","prior_data","prior_ack"):
            assert not getattr(env,attr).is_inference(),attr
        env.reset(seed=44)
        a=torch.zeros((2,6,5),device="cuda:0",dtype=torch.float32)
        d=torch.zeros((2,6),device="cuda:0",dtype=torch.uint8)
        o,re,term,trunc,done,info=env.step(a,d,auto_reset=True)
        assert torch.isfinite(o).all().item()
        assert torch.isfinite(re).all().item()
    stream.synchronize()
    return result


def test_clore_v398_nondeafult_torch_stream_eval_and_reset_parity():
    default=torch.cuda.default_stream("cuda:0")
    other=torch.cuda.Stream(device="cuda:0")
    a=_run_on_stream(default)
    b=_run_on_stream(other)
    for key in (
        "eval_return_mean","eval_energy_mean","eval_collision_rate",
        "eval_gcs_offered","eval_gcs_received","eval_matured_valid_offered",
        "eval_matured_valid_received","eval_overflow",
    ):
        av,bv=a[key],b[key]
        assert av==pytest.approx(bv,abs=1e-5,rel=1e-5),(key,av,bv)
