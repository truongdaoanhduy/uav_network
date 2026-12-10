"""V365 OPTIONAL one-radio-hop, learned DS dissemination. V364 unchanged.

Action meaning differs from V364: code 1..6 selects the *immediate receiving*
UAV, 7 selects the GCS only when one-hop reachable, 0 stays silent. The
selected recipient is the application destination for THIS hop. A peer first
accepts and merges original-source DS. ONLY a later learned action of that
peer may repackage/retransmit its ledger to another peer or the GCS.

In legacy HELLO90/110 baseline, DSDV runs for discovery/reverse ACK. In
V379 Neighbor82 there is NO distance-vector discovery, only direct neighbor
HELLO; source-compatible mode-2 MAC/ACK code is retained. An
optional per-packet visited-mask GUARD prevents the existing DSDV MAC from
auto-forwarding in-flight DATA through an unselected intermediate receiver.
This is per-step application-level relay, NOT a full per-packet policy embedded
into the asynchronous MAC, and must not be advertised as pure DSDV-free RL.
The legacy MAC records such blocked relays as `stats_loop` (visited guard).
"""
from __future__ import annotations

from dataclasses import replace
import math

import torch
import warp as wp

from scripts.gpu.hello_data_experiment_v338 import make_world_params
from scripts.gpu.radio_listen_world_v345 import RadioListenWorldV345
from scripts.gpu.train_joint_radio_v345 import _obs95
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ROUTE_TTL_US,PKT_DATA


@wp.func
def _one_hop_allowed_v365(
    s:NetworkBuffersV67,d:SimDimsV67,e:int,u:int,neighbor:int,
    mission_mask:wp.array3d(dtype=wp.uint8),
)->bool:
    if neighbor<0 or neighbor>=d.n_radio or neighbor==u:
        return False
    if s.radio_alive[e,u]==wp.uint8(0):
        return False
    if neighbor<d.n_uav and (d.enable_peer==0 or mission_mask[e,u,2]==wp.uint8(0)):
        return False
    if neighbor==d.gcs_id and mission_mask[e,u,1]==wp.uint8(0):
        return False
    # No simulator ground-truth distances, gains or positions in the mask.
    # 110B mode uses the successfully decoded telemetry TX timestamp.
    # 90B native DSDV has NO serialized peer timestamp: the received, current
    # direct 1-hop DSDV table entry is its independent neighbor evidence.
    # Never manufacture a HELLO timestamp in the 90B packet cache.
    if d.enable_peer_telemetry != 0:
        last=int(s.hello_rx_at_us[e,u,neighbor])
        if last<0 or s.now[e]<last or s.now[e]-last>=ROUTE_TTL_US:
            return False
    if int(s.route_hop[e,u,neighbor])!=neighbor:
        return False
    if int(s.route_dist[e,u,neighbor])!=1:
        return False
    if s.route_expiry[e,u,neighbor]<=s.now[e]:
        return False
    return s.dirty_dest[e,u,neighbor]!=wp.uint8(0)


@wp.kernel
def mask_one_hop_v365(
    s:NetworkBuffersV67,d:SimDimsV67,
    mission_mask:wp.array3d(dtype=wp.uint8),
    out:wp.array3d(dtype=wp.uint8),
):
    e,u=wp.tid()
    out[e,u,0]=wp.uint8(1)
    for neighbor in range(6):
        out[e,u,neighbor+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,neighbor,mission_mask) else wp.uint8(0)
    out[e,u,7]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)


@wp.kernel
def resolve_one_hop_v365(
    s:NetworkBuffersV67,d:SimDimsV67,
    actions:wp.array2d(dtype=wp.int32),
    dest:wp.array2d(dtype=wp.int32),
    blocked:wp.array(dtype=wp.uint8),
    mission_mask:wp.array3d(dtype=wp.uint8),
):
    e,u=wp.tid()
    dest[e,u]=-1
    if blocked[e]!=wp.uint8(0):
        return
    code=int(actions[e,u])
    if code==0 or s.radio_alive[e,u]==wp.uint8(0):
        return
    # Requests are dirty application intents, before route/mask admission.
    # Keep requested/offered/admitted/delivered as distinct measurements.
    if code==7 and s.dirty_dest[e,u,d.gcs_id]!=wp.uint8(0):
        wp.atomic_add(s.pdr_gcs_requested,e,1)
    if code<1 or code>7:
        return  # existing V341 validate_action marks invalid schema
    neighbor=d.gcs_id if code==7 else code-1
    if _one_hop_allowed_v365(s,d,e,u,neighbor,mission_mask):
        # THIS hop is the application's destination. The receiver merges
        # original-source evidence; a NEW decision on a later step must
        # select another hop. No DSDV implicit forwarding of DATA.
        dest[e,u]=neighbor


@wp.kernel
def _forbid_unselected_intermediate_relay_v365(
    s:NetworkBuffersV67,d:SimDimsV67,
    failed:wp.array(dtype=wp.uint8),
):
    # Called AFTER source DATA injection, BEFORE PHY/MAC begins. Protect
    # every queued DATA for the lifetime of this one-hop attempt, including
    # packets retained because previous PHY ACK was lost. This does NOT
    # rewrite src/dst/gen/ACK, packet hop count, packet lifetime, or PHY.
    # In legacy events_v67 an unintended receiver may decode a packet while
    # DSDV routes change; the `dst != rx` branch admits a new relay ONLY
    # when its visited bit is clear. Mark all nodes EXCEPT the Actor-chosen
    # immediate receiver as forbidden. The receiver's `dst == rx` path stays
    # unchanged, and its MAC/E2E ACK still works. Other radios cannot become
    # implicit DATA relay. Baseline V364 never calls this kernel.
    e,r=wp.tid()
    if failed[e]!=wp.uint8(0):
        return
    count=int(s.q_count[e,r])
    for i in range(count):
        slot=int(s.q_order[e,r,i])
        if s.q_used[e,r,slot]==wp.uint8(0):
            continue
        if int(s.q_type[e,r,slot])!=PKT_DATA:
            continue
        dst=int(s.q_dst[e,r,slot])
        if dst<0 or dst>=d.n_radio or dst==r:
            continue
        s.q_visited[e,r,slot] = (
            d.node_mask_all ^ (wp.uint32(1) << wp.uint32(dst))
        )


class OneHopWorldV365(RadioListenWorldV345):
    def __init__(self,params):
        if not params.zhang_max_fusion_v364 or not params.enable_peer:
            raise ValueError('V365 requires Zhang MAX and peer networking')
        # Class flag has to be set before super constructor's first reset.
        self._v369_hello90_baseline=bool(params.hello90_only_v369)
        super().__init__(params)
        if params.network_information_gain_reward_v387:
            self.buffers['gcs_min_u_v387']=wp.full((self.envs,int(self.network.dims.num_cells)),1.0,dtype=wp.float32,device=self.device)
            self.buffers['gcs_info_delta_v387']=wp.zeros((self.envs,int(self.network.dims.num_cells)),dtype=wp.float32,device=self.device)
        self._v365_hop_mask=wp.zeros((self.envs,6,8),dtype=wp.uint8,device=self.device)

    def _reset_with_device_mask(self,done_wp):
        if 'gcs_min_u_v387' in self.buffers:
            from scripts.gpu.gcs_information_gain_v387 import reset_gcs_info_v387
            self._launch(reset_gcs_info_v387,(self.envs,int(self.network.dims.num_cells)),[
                done_wp,self.buffers['gcs_min_u_v387'],self.buffers['gcs_info_delta_v387']])
        return super()._reset_with_device_mask(done_wp)

    def _capture_hello_offers(self,failed=None):
        # GCS DSDV HELLO must be set BEFORE initial 600ms warmup
        # and again after V339 overwrites it with 100mW each step.
        if self.params.gcs_hello_power_w_v373 != .1:
            from zhang_xue.gpu.kernels.gcs_hello_power_v373 import set_gcs_hello_power_v373
            self._launch(set_gcs_hello_power_v373,self.envs,[
                self.network.state,self.network.dims,
                failed if failed is not None else self.buffers['step_blocked'],
                float(self.params.gcs_hello_power_w_v373),
            ])
        # Required V80 hook happens right AFTER `inject_v67_unfailed`, prior
        # to any MAC event, so route changes during the 1-second event window
        # cannot silently convert selected one-hop DATA into DSDV multihop.
        result=super()._capture_hello_offers(failed)
        blocked=failed if failed is not None else self.buffers['step_blocked']
        self._launch(_forbid_unselected_intermediate_relay_v365,(self.envs,7),[
            self.network.state,self.network.dims,blocked,
        ])
        return result

    def _resolve_application_destination(self,discrete):
        net=self.network
        self._launch(resolve_one_hop_v365,(self.envs,6),[
            net.state,net.dims,discrete,net._dest_buf,
            self.buffers['step_blocked'],self.buffers['mask'],
        ])


def hop_mask_v365(world:OneHopWorldV365,*,learner_device:str='cpu'):
    if not isinstance(world,OneHopWorldV365):
        raise ValueError('V365 mask may not be used on V364 destination world')
    world._launch(mask_one_hop_v365,(world.envs,6),[
        world.network.state,world.network.dims,world.buffers['mask'],
        world._v365_hop_mask,
    ])
    return wp.to_torch(world._v365_hop_mask).to(learner_device,dtype=torch.bool).clone()


def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float=.5):
    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w).clone()
    obs[...,-8:]=hop_mask_v365(world,learner_device=str(obs.device)).to(obs.dtype)
    if obs.shape!=(world.envs,6,95):
        raise RuntimeError('V365 actor ABI must remain (E,6,95)')
    return obs.contiguous()


def make_one_hop_world_v365(*,envs:int=2,seed:int=44,
    rx_power_w:float=.25,idle_power_w:float=.2,enabled:bool=True,
    hello_frame_bytes:int=110,ack_power_w:float=0.1,
    max_events_per_step:int|None=None,gcs_hello_power_w:float=.1,
    neighbor82_v377:bool=False,zhang_once_per_cell_v387:bool|None=None,
    network_information_gain_reward_v387:bool|None=None,
    dsdv_app_ack_priority_v388:bool=False,coalesce_queued_app_ack_v388:bool=False):
    if zhang_once_per_cell_v387 is None:
        # Default factory MUST preserve Zhang Eq.(28) upward recrossing.
        # One-shot discovery is a distinct Neighbor82 trainer ablation.
        zhang_once_per_cell_v387=False
    if type(zhang_once_per_cell_v387) is not bool:
        raise ValueError('zhang_once_per_cell_v387 must be bool or None')
    if network_information_gain_reward_v387 is None:
        network_information_gain_reward_v387=neighbor82_v377
    if type(network_information_gain_reward_v387) is not bool:
        raise ValueError('network_information_gain_reward_v387 must be bool or None')
    if max_events_per_step is not None and (
        type(max_events_per_step) is not int or not 4096<=max_events_per_step<=32768):
        raise ValueError('max_events_per_step must be integer [4096,32768]')
    if not isinstance(ack_power_w,(int,float)) or not math.isfinite(ack_power_w) or not .025<=ack_power_w<=.5:
        raise ValueError('ack_power_w must be in [0.025,0.5] W')
    if not isinstance(gcs_hello_power_w,(int,float)) or not math.isfinite(gcs_hello_power_w) or not .025<=gcs_hello_power_w<=.5:
        raise ValueError('GCS HELLO power must be in [0.025,0.5] W')
    if not isinstance(envs,int) or envs<1:
        raise ValueError('Positive number of worlds required')
    if type(hello_frame_bytes) is not int or hello_frame_bytes not in (82,90,110):
        raise ValueError('hello_frame_bytes must be 82,90,110')
    if type(neighbor82_v377) is not bool or (hello_frame_bytes==82)!=neighbor82_v377:
        raise ValueError('V377 neighbor82 must be selected explicitly with 82B HELLO')
    # Same exact V364 production scenario arguments, isolated world type.
    p=make_world_params(envs=envs,steps=12,seed=seed)
    p=replace(p,routing_profile=('neighbor82' if neighbor82_v377 else 'dsdv'),
        obs_schema_v2=True,enable_peer=True,
        enable_data_mule=True,decentralized_peer_select=True,
        zhang_max_fusion_v364=True,hello90_only_v369=(hello_frame_bytes==90),
        data_power_control_v343=True,radio_listen_energy_v345=enabled,
        neighbor82_v377=neighbor82_v377,
        zhang_once_per_cell_v387=zhang_once_per_cell_v387,
        network_information_gain_reward_v387=network_information_gain_reward_v387,
        dsdv_app_ack_priority_v388=dsdv_app_ack_priority_v388,
        coalesce_queued_app_ack_v388=coalesce_queued_app_ack_v388,
        ack_power_w_v373=float(ack_power_w),
        gcs_hello_power_w_v373=float(gcs_hello_power_w),
        radio_rx_power_w_v345=float(rx_power_w),radio_idle_power_w_v345=float(idle_power_w))
    if max_events_per_step is not None:
        p=replace(p,max_events=max_events_per_step)
    # V369 applies the 90B / 110B radio mode BEFORE the initial 600ms
    # HELLO warmup. Therefore both modes start at episode ID 1 using
    # identical initial geometry/truth on the same seed.
    return OneHopWorldV365(p)
