#!/usr/bin/env python3
"""Runtime-only experimental V243 patch over frozen V229 MATD3.

No frozen source edits. Requires V229 source at /workspace/v229_audit/source,
matching exact canonical learner + V157 scenario SHA256, and v243_actor.py in
this script's directory. Controlled by environment V243_FINAL_NORM=ln|rms|bn.

The original 6 independent critics and optimizer/loss/target-policy-smoothing
remain untouched. THIS IS AN ARCHITECTURE VARIANT, NOT STRICT VANILLA.
"""
import hashlib
import os
import runpy
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path('/workspace/v229_audit/source')
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'research/zhang_xue/src'), str(HERE)]

import torch
from torch import nn
from v243_actor import V243BNMLPActor
import scripts.gpu.v199_independent_bmm as bmm
import scripts.gpu.v200_flexible_config as v200

MODE = os.environ['V243_FINAL_NORM']
if MODE not in ('ln', 'rms', 'bn'):
    raise ValueError('V243_FINAL_NORM must be ln, rms or bn')

# Enforce canonical source identity; do not silently run against newer code.
assert hashlib.sha256((ROOT / 'uav_network/algorithms/baselines/canonical_continuous.py').read_bytes()).hexdigest() == 'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
assert hashlib.sha256((ROOT / 'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml').read_bytes()).hexdigest() == '8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
assert v200.ALLOWED_REPLAY == (262144, 524288, 655360, 1024000)
v200.ALLOWED_REPLAY = (65536,) + v200.ALLOWED_REPLAY  # isolated 8GiB pilot

torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

original_forward = bmm.batched_ensemble_forward


def forward_ensemble(nets, inputs):
    if inputs.ndim != 3 or inputs.shape[0] != len(nets):
        raise ValueError('Expected [6,batch,features] ensemble input')
    if isinstance(nets[0], V243BNMLPActor):
        assert len(nets) == 6 and all(isinstance(x, V243BNMLPActor) for x in nets)
        return torch.stack([m(inputs[i]) for i, m in enumerate(nets)], dim=0)
    return original_forward(nets, inputs)  # original critics untouched


bmm.batched_ensemble_forward = forward_ensemble
original_init = bmm.IndependentBMMMATD3.__init__


def init_v243(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    assert self.num_uavs == 6 and self.act_dim == 2
    self.actors = nn.ModuleList([V243BNMLPActor(MODE) for _ in range(6)]).to(self.device)
    self.target_actors = deepcopy(self.actors).to(self.device)
    self.target_actors.requires_grad_(False)
    self.target_actors.eval()  # target running statistics never update on target Q forward
    self.actor_opts = [torch.optim.Adam(m.parameters(), lr=float(self.config.matd3.learning_rate))
                       for m in self.actors]
    assert all(p.dtype == torch.float32 for p in self.parameters())


bmm.IndependentBMMMATD3.__init__ = init_v243
original_act = bmm.IndependentBMMMATD3.act_batch


def act_batch_with_frozen_bn_stats(self, *args, **kwargs):
    # Real-world rollout uses running statistics, does not mutate BN buffers.
    statuses = [actor.training for actor in self.actors]
    try:
        for actor in self.actors:
            actor.eval()
        return original_act(self, *args, **kwargs)
    finally:
        for actor, status in zip(self.actors, statuses):
            actor.train(status)


bmm.IndependentBMMMATD3.act_batch = act_batch_with_frozen_bn_stats
original_polyak = bmm._polyak


def polyak_including_bn_buffers(self, with_actor):
    original_polyak(self, with_actor)
    if with_actor:
        with torch.no_grad():
            for online, target in zip(self.actors, self.target_actors):
                src = dict(online.named_buffers())
                dest = dict(target.named_buffers())
                if src.keys() != dest.keys():
                    raise RuntimeError('Online/target BatchNorm buffer schema mismatch')
                for name in src:
                    dest[name].copy_(src[name])
                target.eval()


bmm._polyak = polyak_including_bn_buffers

# A diagnostic is truly read-only: disable BN statistics updates during probes.
import scripts.gpu.v214_readonly_probe as v214
original_probe = v214.critic_action_probe


def probe_without_bn_stat_mutation(learner, batch, **kwargs):
    actors = list(learner.actors)
    statuses = [actor.training for actor in actors]
    try:
        for actor in actors:
            actor.eval()
        return original_probe(learner, batch, **kwargs)
    finally:
        for actor, status in zip(actors, statuses):
            actor.train(status)


v214.critic_action_probe = probe_without_bn_stat_mutation

if __name__ == '__main__':
    sys.argv[0] = str(ROOT / 'scripts/gpu/v214_observe_runner.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
