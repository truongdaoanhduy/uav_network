"""Experimental V133-compatible power/recipient action ABIs (never canonical).

Action is local: power W in [0.025, 0.1], destination=0 SILENT
(app-layer no new DATA, NOT a 0 W physical radio/off state),
1..6 a directly heard UAV, 7 GCS.
SILENT never changes control-frame PHY; unused power head is masked before PHY.
IMPORTANT: variable power on NON-SILENT steps still scales HELLO/ACK as well as DATA because
Warp MAC uses a shared channel-gain row; disabled by default pending
per-frame PHY separation. Baseline 100mW remains accurate. A peer is an APPLICATION recipient:
with data-mule enabled it may subsequently upload its evidence to GCS.
HELLO/DV still selects the PHYSICAL next hop of queued packets.
This is NOT a learned arbitrary next-hop replacement.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Beta, Categorical

from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80

TX_MIN_W = 0.025
TX_MAX_W = 0.10
TX_BASE_W = 0.10
PA_EFFICIENCY = 0.20
RADIO_CIRCUIT_W = 0.50


def radio_tx_dc_energy_j(power_w, airtime_s):
    """PA + radio circuit DC energy; excludes rotor propulsion."""
    return (RADIO_CIRCUIT_W + power_w / PA_EFFICIENCY) * airtime_s

NUM_UAVS = 6
GCS_CHOICE = 7
ACTION_CHOICES = 8

if HAS_WARP:
    @wp.kernel
    def choose_experiment_recipient(
        radio_alive: wp.array2d(dtype=wp.uint8),
        dirty: wp.array3d(dtype=wp.uint8),
        route_hop: wp.array3d(dtype=wp.int8),
        route_expiry: wp.array3d(dtype=wp.int32),
        now: wp.array(dtype=wp.int32),
        chosen: wp.array2d(dtype=wp.int32),
        out: wp.array2d(dtype=wp.int32),
    ):
        e,u=wp.tid()
        c=chosen[e,u]
        out[e,u]=-1
        if c<=0 or c>7 or radio_alive[e,u]==wp.uint8(0):
            return
        dest=(c-1) if c<=6 else 6
        if dest==u:
            return
        if dirty[e,u,dest]==wp.uint8(0) or route_expiry[e,u,dest]<=now[e]:
            return
        nh=int(route_hop[e,u,dest])
        if nh<0:
            return
        if dest!=6 and nh!=dest:
            return  # only direct, HELLO-known peers may be named recipients
        out[e,u]=dest

    @wp.kernel
    def scale_power_channel_rows(
        gain: wp.array3d(dtype=wp.float32),
        power_w: wp.array2d(dtype=wp.float32),
        base_w: float,
    ):
        e,u=wp.tid()
        factor=power_w[e,u]/base_w
        for rx in range(7):
            gain[e,u,rx]=gain[e,u,rx]*factor

    @wp.kernel
    def correct_pa_energy_charge(
        battery: wp.array2d(dtype=wp.float32),
        battery_comp: wp.array2d(dtype=wp.float32),
        power_w: wp.array2d(dtype=wp.float32),
        tx_airtime: wp.array2d(dtype=wp.int32),
        base_w: float,
    ):
        e,u=wp.tid()
        # Baseline shield already charged (0.5+base_w/0.2)*airtime.
        # Apply delta with Kahan compensation: target (0.5+power_w/0.2).
        delta=(base_w-power_w[e,u]) / 0.20 * (float(tx_airtime[e,u]) * 1.0e-6)
        y=delta-battery_comp[e,u]
        new_b=battery[e,u]+y
        battery_comp[e,u]=(new_b-battery[e,u])-y
        battery[e,u]=wp.max(0.0,new_b)


def local_route_mask(network) -> torch.Tensor:
    """Only this UAV's own HELLO/DV state and dirty watermarks; no peer truth."""
    n=network
    s=n.data
    now=wp.to_torch(s["now"]).reshape(-1,1,1)
    routes=wp.to_torch(s["route_hop"])[:,:6,:]
    expiry=wp.to_torch(s["route_expiry"])[:,:6,:]
    dirty=wp.to_torch(s["dirty_dest"])[:,:6,:].bool()
    alive=wp.to_torch(s["radio_alive"])[:,:6].bool()
    ids=torch.arange(6,device=routes.device)
    direct=routes[:,:,:6]==ids.reshape(1,1,6)
    direct=direct & (ids.reshape(1,6,1)!=ids.reshape(1,1,6))
    if not bool(n.dims.enable_peer):
        direct=torch.zeros_like(direct)
    peers=direct & (expiry[:,:,:6]>now) & dirty[:,:,:6] & alive.unsqueeze(-1)
    gcs=(routes[:,:,6]>=0) & (expiry[:,:,6]>now.squeeze(2)) & dirty[:,:,6] & alive
    silent=torch.ones((*peers.shape[:2],1),dtype=torch.bool,device=peers.device)
    return torch.cat((silent,peers,gcs.unsqueeze(-1)),dim=-1)


class PowerRelayActor(nn.Module):
    """Trainable local communication head; NOT original MATD3/MASAC source."""
    def __init__(self,obs_dim:int,hidden:int=64):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(14+35+ACTION_CHOICES,hidden),
                                 nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.power_beta=nn.Linear(hidden,2)
        self.route_logits=nn.Linear(hidden,ACTION_CHOICES)

    def forward(self,obs,valid_mask):
        if obs.ndim!=3 or valid_mask.shape!=(*obs.shape[:2],ACTION_CHOICES):
            raise ValueError("Invalid (E,U,D) observation or (E,U,8) mask")
        if obs.shape[-1] != 549:
            raise ValueError("Communication actor requires 549 raw non-oracle Warp observations")
        # Local self/GCS/queue state + 35 HELLO-derived neighbor telemetry.
        # Never read the global world position buffer or privileged critic truth.
        z=torch.cat((obs[...,:14],obs[...,-35:],valid_mask.float()),dim=-1)
        h=self.local(z)
        ab=torch.nn.functional.softplus(self.power_beta(h))+1.01
        logits=self.route_logits(h).masked_fill(~valid_mask,-1e9)
        return Beta(ab[...,0],ab[...,1]),Categorical(logits=logits)

    def sample(self,obs,valid_mask,deterministic=False):
        power_dist,route_dist=self.forward(obs,valid_mask)
        unit=(power_dist.mean if deterministic else power_dist.sample()).clamp(1e-5,1-1e-5)
        dest=(route_dist.probs.argmax(-1) if deterministic else route_dist.sample())
        power=TX_MIN_W+(TX_MAX_W-TX_MIN_W)*unit
        # When application action is SILENT, TX power is not selected for a
        # new DATA packet. Score-function gradient must not train that head.
        # HELLO/ACK may still transmit; silent != radio shutdown.
        lp_power=power_dist.log_prob(unit)
        logprob=torch.where(dest==0,torch.zeros_like(lp_power),lp_power)+route_dist.log_prob(dest)
        return dest.to(dtype=torch.int32),power.to(dtype=torch.float32),logprob

@dataclass
class RelayStepResult:
    obs:object
    mask:object
    reward:object
    terminated:object
    truncated:object
    done:object


class ExperimentalPowerRelayWorld(WarpParallelMissionV80):
    """Experimental E×6 policy recipient + per-UAV PHY power, base unchanged."""
    def __init__(self,params,*,allow_unverified_shared_frame_power:bool=False):
        # True only for reproducing historical P3 experiments. This is NOT
        # per-frame data-power isolation: control HELLO & ACK are scaled too.
        self.allow_unverified_shared_frame_power=bool(allow_unverified_shared_frame_power)
        if params.enable_peer != params.enable_data_mule:
            raise ValueError("Experimental power-only: PEER and mule must both be off; relay: both on")
        if abs(params.tx_power_w-TX_BASE_W)>1e-8:
            raise ValueError("Experiment pins base PHY to 0.1 W before per-UAV scaling")
        super().__init__(params)
        self.last_valid_route=None

    def step_experiment(self,continuous,recipient,power_w,strict_mask=True):
        from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67,inject_v67
        from zhang_xue.gpu.kernels.mission_v79_kernels import _reward_v79,_sense_visible_v79
        from zhang_xue.gpu.kernels.mission_v80_shield import _candidate_v80,_move_v80
        from zhang_xue.gpu.kernels.mission_v93_validation import validate_actions_v93
        p=self.params
        E=self.envs
        if (tuple(continuous.shape)!=(E,6,2) or tuple(recipient.shape)!=(E,6)
                or tuple(power_w.shape)!=(E,6)):
            raise ValueError("Experimental actions require (E,6,2), (E,6), (E,6)")
        selection=wp.to_torch(recipient)
        power=wp.to_torch(power_w)
        if not (torch.isfinite(power).all().item() and
                ((power>=TX_MIN_W-1e-6)&(power<=TX_MAX_W+1e-6)).all().item()
                and ((selection>=0)&(selection<=7)).all().item()):
            raise ValueError("Power or recipient out of bounds: fail closed")
        if (not self.allow_unverified_shared_frame_power and
                bool(((power-TX_BASE_W).abs()>1e-6).any().item())):
            raise ValueError(
                "Fail-closed: variable power would scale HELLO/ACK control "
                "frames; per-frame MAC power snapshots are not implemented. "
                "Use a pinned 100mW run or explicitly opt in only for historical "
                "non-parity P3 reproducibility."
            )
        # V135 P3-SILENT gate: the Beta power sample is inactive when
        # recipient=0 (no application DATA). Control HELLO/ACK still use
        # native 100mW. Omitting this mask made a score-function-inactive
        # action change the physical radio and the battery.
        physical_power=torch.where(selection==0,torch.full_like(power,TX_BASE_W),power)
        physical_power_wp=wp.from_torch(physical_power.contiguous())
        w=self.buffers;n=self.network
        self._launch(compute_dirty_dest_v67,(E,6,7),[n.state,n.dims])
        valid=local_route_mask(n)
        if strict_mask and not valid.gather(-1,selection.long().unsqueeze(-1)).all().item():
            raise ValueError("Invalid or stale local receiver route: fail closed")
        legacy_compat=torch.where(selection==GCS_CHOICE,1,torch.where(selection==0,0,2))
        # Wrap tensor references without moving them through CPU.
        legacy_wp=wp.from_torch(legacy_compat.to(dtype=torch.int32))
        self._launch(validate_actions_v93,E,[continuous,legacy_wp,w["failed"],w["safety_reason"]])
        self._launch(choose_experiment_recipient,(E,6),[
            n.data["radio_alive"],n.data["dirty_dest"],n.data["route_hop"],
            n.data["route_expiry"],n.data["now"],recipient,n._dest_buf])
        self._launch(inject_v67,(E,6),[n.state,n.dims,n._dest_buf])
        self._capture_hello_offers()
        self._launch(scale_power_channel_rows,(E,6),[n.data["gain"],physical_power_wp,TX_BASE_W])
        n.step(duration_us=1_000_000,max_events=p.max_events,tx_power_w=TX_BASE_W,
               cca_threshold_w=self.cca_w,noise_w=p.noise_power_w,
               snr_threshold=self.snr_lin,check_host_guards=False)
        # Fix P3 depleted-radio resurrection: original _move_v80 kills a radio
        # when its nominal 100mW energy charge reaches battery 0. Apply the
        # known Ptx-vs-nominal PA energy delta BEFORE _move_v80's depletion
        # decision. Never refund energy after it has latched radio_alive=0.
        self._launch(correct_pa_energy_charge,(E,6),[
            w["battery"],w["battery_comp"],physical_power_wp,n.data["tx_airtime"],TX_BASE_W])
        self._launch(_candidate_v80,(E,6),[
            continuous,w["velocities"],w["candidates"],float(p.dt_s),
            float(p.v_max_mps),float(p.a_max_mps2)])
        self._launch(_move_v80,E,[
            w["positions"],w["velocities"],w["candidates"],w["v_safe"],w["pos_xy"],
            w["battery"],w["battery_comp"],self.build_wp,len(self.buildings),n.state,
            w["failed"],w["safety_reason"],w["unsafe_mask"],w["intervention"],
            float(p.dt_s),float(p.v_max_mps),float(p.a_max_mps2),
            float(p.uav_safe_distance_m),float(self.pa_dc_w),
            int(p.strict_braking_terminate)])
        self._update_phy()  # restore purely geometric gain after MAC effective-power step
        self._launch(_sense_visible_v79,(E,6),[
            n.state,w["positions"],w["truth"],w["episode_step"],w["episode_id"],
            w["battery"],w["unsafe_mask"],w["failed"],self.build_wp,len(self.buildings),
            int(p.seed),float(p.pd),float(p.pf),float(p.ds_aoi_eta),
            int(p.static_raw_count),int(p.sensor_revisit_cooldown_steps)])
        self._launch(_reward_v79,E,[
            n.state,w["truth"],w["team_u_prev"],w["gcs_tp"],w["gcs_tp_active"],
            w["gcs_tp_drops"],w["gcs_fp"],w["gcs_fp_ever"],w["battery"],
            w["episode_step"],w["failed"],w["intervention"],w["reward"],
            w["reward_components"],w["terminated"],w["truncated"],w["done"],
            w["termination_reason"],self.logmf,self.logme,float(p.ds_aoi_eta),
            int(p.static_raw_count),float(p.confirm_th),float(p.ds_uncertainty_ceiling),
            float(p.r_tp),float(p.r_fp),float(p.fp_hold),int(p.enable_fp_unlatch),
            float(p.safety_failure_penalty),float(p.w_aoi),float(p.w_loc_team),
            float(p.w_blocked_motion),float(p.lambda_b),
            float(p.continuous_aoi_penalty_w),float(p.t_ref_s),int(p.horizon),
            int(p.shared_coverage_reward),
            {"ds_ignorance":0,"deng_entropy":1,"first_visit":2}[p.exploration_reward_mode]])
        self._observe()
        return w["obs"],w["mask"],w["reward"],w["terminated"],w["truncated"],w["done"]
