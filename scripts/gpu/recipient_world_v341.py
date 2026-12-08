"""V341 direct 8-way application recipient API backed by decoded HELLO mask."""
from __future__ import annotations
from dataclasses import replace

import torch
import warp as wp

from scripts.gpu.hello_data_experiment_v338 import make_world_params
from scripts.gpu.peer_ds_evidence_v340 import HelloPeerEvidenceWorldV340
from zhang_xue.gpu.kernels.dest_v341 import (
    validate_recipient8_v341,resolve_recipient8_v341,mask_recipient8_v341,
)


class HelloRecipientWorldV341(HelloPeerEvidenceWorldV340):
    def __init__(self,params):
        super().__init__(params)
        self._recipient8=wp.zeros((self.envs,6,8),dtype=wp.uint8,device=self.device)

    def _validate_application_actions(self,continuous,discrete):
        w=self.buffers
        self._launch(validate_recipient8_v341,self.envs,[
            continuous,discrete,w['failed'],w['safety_reason'],w['done'],w['step_blocked'],
        ])

    def _resolve_application_destination(self,discrete):
        w=self.buffers;n=self.network
        self._launch(resolve_recipient8_v341,(self.envs,6),[
            n.state,n.dims,discrete,n._dest_buf,w['step_blocked'],w['mask'],
        ])


def make_recipient_world_v341(*,envs:int=2,seed:int=44,enable_data_mule:bool=True):
    base=make_world_params(envs=envs,steps=8,seed=seed)
    params=replace(base,obs_schema_v2=True,enable_peer=True,
        enable_data_mule=enable_data_mule,decentralized_peer_select=True)
    return HelloRecipientWorldV341(params)


def recipient_mask_v341(world:HelloRecipientWorldV341,*,learner_device:str='cpu'):
    if not isinstance(world,HelloRecipientWorldV341):
        raise ValueError('V341 recipient masks require direct-destination world')
    n=world.network
    # The prior simulation step injects DATA before performing sensing; its
    # cached dirty_dest is therefore one sensor update behind the Actor.
    # Refresh it from the *current local ledger/ACK state* before each new
    # policy decision. This modifies only derived destination readiness, not
    # evidence, routes or packet queues. Default compact3 runtimes unchanged.
    from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67_unfailed
    world._launch(compute_dirty_dest_v67_unfailed,(world.envs,6,7),[
        n.state,n.dims,world.buffers['step_blocked'],
    ])
    world._launch(mask_recipient8_v341,(world.envs,6),[
        n.state,n.dims,world.buffers['mask'],world._recipient8,
    ])
    return wp.to_torch(world._recipient8).to(learner_device,dtype=torch.bool).clone()
