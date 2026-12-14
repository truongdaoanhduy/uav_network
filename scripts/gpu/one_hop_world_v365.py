"""V407 Neighbor82 source; full historical design notes in docs/V407_MIGRATED_CODE_HEADER_NOTES.md."""
from __future__ import annotations

from dataclasses import replace, asdict
from scripts.gpu.v411_dynamic_phy_config import validate_factory_rf_opts_v411, apply_phy_optin_v411
import math

import torch
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:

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
        # 110B mode uses receiver-side HELLO decoding completion time,
        # NOT the sender's original TX timestamp (D4-17).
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
        def __init__(self,params,*,learned_ack_power_v392:bool|None=None):
            if learned_ack_power_v392 is None:
                learned_ack_power_v392 = bool(params.neighbor82_v377)
            if type(learned_ack_power_v392) is not bool:
                raise ValueError('learned_ack_power_v392 must be bool or None')
            if not params.zhang_max_fusion_v364 or not params.enable_peer:
                raise ValueError('V365 requires Zhang MAX and peer networking')
            if learned_ack_power_v392 and (not params.neighbor82_v377 or params.ack_power_w_v373!=.1):
                raise ValueError('V392 per-UAV ACK learning requires Neighbor82 and 100mW reference')
            # The V395 Neighbor82 production profile owns Zhang V288 discovery.
            # Legacy V79 AoI/FP shaping is a DIFFERENT research objective.
            if params.neighbor82_v377 and any(float(x)!=0.0 for x in
                    (params.r_tp,params.w_aoi,params.r_fp,params.fp_hold)):
                raise ValueError('V395 Neighbor82 forbids legacy V79 reward terms')
            if params.neighbor82_v377:
                from scripts.gpu.v395_active_config_contract import validate_v395_neighbor82_contract
                validate_v395_neighbor82_contract(params)
            self._v369_hello90_baseline=bool(params.hello90_only_v369)
            self._learned_ack_power_v392=bool(learned_ack_power_v392)
            super().__init__(params)

        def _configure_before_initial_reset(self) -> None:
            # A one-hop *mission* is not a raw DSDV source network. This
            # device-side immutable profile is needed even for DSDV90/110.
            self.network.dims.mission_one_hop_guard_v396 = 1
            # D5-17: enable the learned-ACK setting BEFORE the parent computes
            # its full-step energy reserve and performs initial world reset.
            if self._learned_ack_power_v392:
                self.network.dims.ack_power_control_v392=1
            super()._configure_before_initial_reset()
            if self.params.c3_gates_cognition_v401:
                cells=int(self.network.dims.num_cells)
                self.buffers['gcs_ds_cache_v407']=wp.zeros((self.envs,cells,3),dtype=wp.float32,device=self.device)
                self.buffers['gcs_tp_active_pre_reward_v407']=wp.zeros((self.envs,cells),dtype=wp.uint8,device=self.device)
            params=self.params
            if params.network_information_gain_reward_v387:
                self.buffers['gcs_min_u_v387']=wp.full((self.envs,int(self.network.dims.num_cells)),1.0,dtype=wp.float32,device=self.device)
                self.buffers['gcs_info_delta_v387']=wp.zeros((self.envs,int(self.network.dims.num_cells)),dtype=wp.float32,device=self.device)
                self.buffers['gcs_info_frozen_v407']=wp.zeros((self.envs,int(self.network.dims.num_cells)),dtype=wp.uint8,device=self.device)
                self.buffers['gcs_info_last_ep_v387']=wp.full((self.envs,),-1,dtype=wp.int32,device=self.device)
                self.buffers['gcs_info_last_step_v387']=wp.full((self.envs,),-1,dtype=wp.int32,device=self.device)
            self._v365_hop_mask=wp.zeros((self.envs,6,8),dtype=wp.uint8,device=self.device)

        @property
        def rf_max_w(self)->float:
            return 0.1 if self.params.neighbor82_v377 else 0.5

        def step_radio_power(self,xy,dest,hello_power_w,data_power_w,*,
                             ack_power_w:torch.Tensor|None=None,strict:bool|None=None):
            if strict is None:
                strict=torch.device(str(self.device)).type=='cpu'
            from scripts.gpu.neighbor82_rf_guard_v399 import validate_actor_action_v405
            invalid_actor=validate_actor_action_v405(self,xy,dest,strict)
            if not strict and not self.params.neighbor82_v377:
                from scripts.gpu.neighbor82_rf_guard_v399 import sanitize_legacy_actor_rf_v412
                hello_power_w,data_power_w=sanitize_legacy_actor_rf_v412(self,hello_power_w,data_power_w,invalid_actor)
            if ack_power_w is not None and not self._learned_ack_power_v392:
                raise ValueError('ACK power action requires learned V392 ACK mode')
            if not self._learned_ack_power_v392 and self.params.neighbor82_v377:
                from scripts.gpu.neighbor82_rf_guard_v399 import validate_two_rf
                hello_power_w,data_power_w=validate_two_rf(self,hello_power_w,data_power_w,strict,invalid_actor)
            if self._learned_ack_power_v392:
                from scripts.gpu.one_hop_action_units_v383 import enforce_same_device_v395
                for name, power in (("HELLO",hello_power_w),("DATA",data_power_w),
                                    ("ACK",ack_power_w)):
                    if power is None:
                        if name != 'ACK':
                            raise ValueError(f'{name} RF power must be a tensor, not None')
                        continue  # Explicit V392 legacy ACK fallback only.
                    if not isinstance(power,torch.Tensor) or power.dtype!=torch.float32 or tuple(power.shape)!=(self.envs,6):
                        raise ValueError(f'{name} RF power must have FP32 shape (envs,6)')
                    enforce_same_device_v395(power,self.device,f'{name} RF power')
                    if strict and not bool(torch.isfinite(power).all()):
                        raise ValueError(f'{name} RF power must be finite')
                    if strict and not bool(((power>=.025-1e-7)&(power<=.1+1e-7)).all()):
                        raise ValueError(f'{name} RF power outside [0.025,0.1] W')
                if not strict:
                    from scripts.gpu.neighbor82_rf_guard_v399 import sanitize_three_rf
                    hello_power_w,data_power_w,ack_power_w=sanitize_three_rf(
                        self,hello_power_w,data_power_w,ack_power_w,invalid_actor)
                hello_power_w=hello_power_w.clamp(.025,.1)
                data_power_w=data_power_w.clamp(.025,.1)
                if ack_power_w is not None:
                    ack_setting=torch.cat((ack_power_w.clamp(.025,.1),
                        torch.full_like(ack_power_w[:,:1],.1)),dim=1).contiguous()
                    # Parent has already had all XY/dst/power checks mirrored;
                    # this is the first RF setting mutation of the new step.
                    wp.copy(self.network.data['ack_power_setting_v392'],wp.from_torch(ack_setting))
            return super().step_radio_power(
                xy,dest,hello_power_w,data_power_w,strict=strict)

        def set_ack_power_v392(self,ack_power_w:torch.Tensor,*,strict:bool|None=None):
            """Legacy immediate ACK setter; V395 production uses atomic step_radio_power."""
            if strict is None:
                strict=torch.device(str(self.device)).type=='cpu'
            if self.network.dims.ack_power_control_v392 != 1:
                raise ValueError('V392 ACK learning is not enabled')
            if not isinstance(ack_power_w,torch.Tensor) or ack_power_w.dtype != torch.float32:
                raise ValueError('ACK RF action must be a FP32 tensor')
            if tuple(ack_power_w.shape)!=(self.envs,6) or (strict and not bool(torch.isfinite(ack_power_w).all())):
                raise ValueError('ACK RF action must be finite (envs,6)')
            if strict and not bool(((ack_power_w>=.025-1e-7)&(ack_power_w<=.1+1e-7)).all()):
                raise ValueError('ACK RF power outside physical [0.025,0.1] W')
            from scripts.gpu.one_hop_action_units_v383 import enforce_same_device_v395
            enforce_same_device_v395(ack_power_w,self.device,'ACK RF power')
            safe=ack_power_w.clamp(.025,.1)
            if not strict:
                bad=((~torch.isfinite(ack_power_w)) |
                    (ack_power_w<.025-1e-7) |
                    (ack_power_w>.1+1e-7)).any(dim=1)
                from scripts.gpu.neighbor82_rf_guard_v399 import active_worlds_v414
                active=active_worlds_v414(self)
                bad=bad & active
                wp.to_torch(self.network.data['overflow']).bitwise_or_(bad.to(torch.uint8))
                prior=wp.to_torch(self.network.data['ack_power_setting_v392'])[:,:6]
                safe=torch.where((bad | ~active)[:,None],prior,
                    torch.nan_to_num(ack_power_w,nan=.1,posinf=.1,neginf=.025).clamp(.025,.1))
            powers=torch.cat((safe,torch.full_like(safe[:,:1],.1)),dim=1).contiguous()
            wp.copy(self.network.data['ack_power_setting_v392'],wp.from_torch(powers))

        def _reset_with_device_mask(self,done_wp):
            from zhang_xue.gpu.kernels.diagnostic_reset_v383 import reset_routing_scratch_v414
            self._launch(reset_routing_scratch_v414,(self.envs,6),[
                done_wp,self._v365_hop_mask,self.network._dest_buf])
            if 'gcs_min_u_v387' in self.buffers:
                from scripts.gpu.gcs_information_gain_v387 import reset_gcs_info_v387
                self._launch(reset_gcs_info_v387,(self.envs,int(self.network.dims.num_cells)),[
                    done_wp,self.buffers['gcs_min_u_v387'],self.buffers['gcs_info_delta_v387']])
                from scripts.gpu.gcs_information_gain_v387 import reset_gcs_info_frozen_v407
                self._launch(reset_gcs_info_frozen_v407,(self.envs,int(self.network.dims.num_cells)),[
                    done_wp,self.buffers['gcs_info_frozen_v407']])
                from scripts.gpu.gcs_information_gain_v387 import _reset_gcs_info_cache_v395
                self._launch(_reset_gcs_info_cache_v395,self.envs,[
                    done_wp,self.buffers['gcs_info_last_ep_v387'],self.buffers['gcs_info_last_step_v387']])
            return super()._reset_with_device_mask(done_wp)

        def _capture_hello_offers(self,failed=None):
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

        def export_state_dict(self) -> dict:
            """Export all owned Warp arrays and metadata for exact checkpoint resume (T3-LIMIT-06)."""
            from scripts.gpu.one_hop_checkpoint_v383 import world_arrays, source_digest
            arrays = {
                k: torch.from_numpy(v.numpy().copy())
                for k, v in world_arrays(self).items()
            }
            return {
                'schema': 'V395_ONEHOP_WORLD_STATE',
                'envs': int(self.envs),
                'horizon': int(self.params.horizon),
                'seed': int(self.params.seed),
                'world_params': asdict(self.params),
                'source_digest': source_digest(),
                'network_routing_profile': str(self.network.routing_profile),
                'learned_ack_power_v392': bool(self._learned_ack_power_v392),
                'arrays': arrays,
            }

        def load_state_dict(self, state: dict) -> None:
            """Restore all owned Warp arrays from export_state_dict(); fail closed on mismatch."""
            from scripts.gpu.one_hop_checkpoint_v383 import world_arrays, source_digest, is_ephemeral_world_key
            if not isinstance(state, dict) or state.get('schema') != 'V395_ONEHOP_WORLD_STATE':
                raise ValueError('OneHopWorldV365 state schema mismatch')
            if int(state.get('envs', -1)) != int(self.envs):
                raise ValueError(f"OneHopWorldV365 envs mismatch: {state.get('envs')} != {self.envs}")
            if bool(state.get('learned_ack_power_v392', False)) != bool(self._learned_ack_power_v392):
                raise ValueError('OneHopWorldV365 learned_ack_power_v392 mismatch')
            if int(state.get('horizon', -1)) != int(self.params.horizon):
                raise ValueError('OneHopWorldV365 checkpoint horizon mismatch')
            if int(state.get('seed', -1)) != int(self.params.seed):
                raise ValueError('OneHopWorldV365 checkpoint seed mismatch')
            if state.get('world_params') != asdict(self.params):
                raise ValueError('OneHopWorldV365 full physical/scenario parameter mismatch')
            if state.get('network_routing_profile') != str(self.network.routing_profile):
                raise ValueError('OneHopWorldV365 network routing profile mismatch')
            if state.get('source_digest') != source_digest():
                raise ValueError('OneHopWorldV365 runtime source digest mismatch')
            saved_arrays = state.get('arrays')
            if isinstance(saved_arrays, dict):
                saved_arrays = {k:v for k,v in saved_arrays.items() if not is_ephemeral_world_key(k)}
            if not isinstance(saved_arrays, dict):
                raise ValueError('OneHopWorldV365 state missing arrays dict')
            local_arrays = world_arrays(self)
            if set(saved_arrays.keys()) != set(local_arrays.keys()):
                raise ValueError('OneHopWorldV365 Warp array layout mismatch')
            for k, dst in local_arrays.items():
                src = saved_arrays[k]
                if not isinstance(src, torch.Tensor):
                    raise ValueError(f'OneHopWorldV365 array {k} is not a torch.Tensor')
                # Warp array dtype is metadata: NEVER D2H copy the old GPU
                # buffer just to ask about its dtype. Validate ALL first.
                target_np_dtype = wp.dtype_to_numpy(dst.dtype)
                src_np = src.detach().cpu().numpy()
                if tuple(src_np.shape) != tuple(dst.shape) or src_np.dtype != target_np_dtype:
                    raise ValueError(
                        f'OneHopWorldV365 array {k} shape/dtype mismatch: '
                        f'{src_np.shape}/{src_np.dtype} vs {dst.shape}/{target_np_dtype}'
                    )
            for k, dst in local_arrays.items():
                src = saved_arrays[k].detach()
                # Warp 1.18 from_torch cannot wrap torch.uint16/uint32/uint64.
                # Checkpoint upload is a host operation; use Warp's typed
                # assignment for only these types. Never inspect dst.numpy().
                if src.dtype in (torch.uint16, torch.uint32, torch.uint64):
                    dst.assign(src.cpu().numpy())
                else:
                    src_t = src.to(device=self.device).contiguous()
                    wp.copy(dst, wp.from_torch(src_t))
            from zhang_xue.gpu.gcs_ds_cache_v407 import reset_ds_cache_state_v412
            all_rows=wp.full(self.envs,1,dtype=wp.uint8,device=self.device)
            reset_ds_cache_state_v412(self,all_rows)

    def hop_mask_v365(world:OneHopWorldV365,*,learner_device:str|None=None,only_mask_u8=None):
        if not isinstance(world,OneHopWorldV365):
            raise ValueError('V365 mask may not be used on V364 destination world')
        target=str(world.device) if learner_device is None else str(learner_device)
        if only_mask_u8 is not None:
            from scripts.gpu.one_hop_masked_v409 import mask_one_hop_masked_v409
        kernel=mask_one_hop_masked_v409 if only_mask_u8 is not None else mask_one_hop_v365
        world._launch(kernel,(world.envs,int(world.network.dims.n_uav)),[
            world.network.state,world.network.dims,world.buffers['mask'],
            world._v365_hop_mask,*([only_mask_u8] if only_mask_u8 is not None else []),
        ])
        return wp.to_torch(world._v365_hop_mask).to(device=target,dtype=torch.bool,copy=(only_mask_u8 is None))

    def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float=.5,learner_device:str|None=None,prior_ack:torch.Tensor|None=None,strict_host_checks:bool|None=None):
        if strict_host_checks is None:
            strict_host_checks=torch.device(str(world.device)).type=='cpu'
        base=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w,learner_device=learner_device,prior_ack=prior_ack,strict_host_checks=strict_host_checks,include_mask=False)
        hop_mask=hop_mask_v365(world,learner_device=str(base.device)).to(base.dtype)
        obs=torch.cat((base,hop_mask),dim=-1)
        expected=96 if prior_ack is not None else 95
        if obs.shape!=(world.envs,6,expected):
            raise RuntimeError(f'V365 Actor ABI expected (E,6,{expected}), got {obs.shape}')
        return obs.contiguous()

    def make_one_hop_world_v365(*,envs:int=2,seed:int=44,device:str='cpu',
        rx_power_w:float=.25,idle_power_w:float=.2,enabled:bool=True,
        hello_frame_bytes:int=110,ack_power_w:float=0.1,
        max_events_per_step:int|None=None,gcs_hello_power_w:float=.1,
        neighbor82_v377:bool=False,learned_ack_power_v392:bool|None=None,
        source_multichannel:bool=False,  # V403 opt-in source 1/6/11, V395 remains channel1
        accel_energy_optin_v393:bool=False,dsdv_anti_farm_v394:bool=False,
        zhang_once_per_cell_v387:bool|None=None,
        c3_gates_cognition_v401:bool|None=None,
        network_information_gain_reward_v387:bool|None=None,
        swept_penalty_optin:bool|None=None,
        horizon:int|None=None,
        dsdv_app_ack_priority_v388:bool=False,coalesce_queued_app_ack_v388:bool=False,
        source_dynamic_phy_v411:bool=False,dynamic_phy_slices_v411:int=10):
        validate_factory_rf_opts_v411(source_dynamic_phy_v411,dynamic_phy_slices_v411,
                                     source_multichannel,dsdv_anti_farm_v394)
        if dsdv_anti_farm_v394:
            if neighbor82_v377 or hello_frame_bytes not in (90,110):
                raise ValueError('dsdv anti-farm requires HELLO90/110 DSDV')
            if zhang_once_per_cell_v387 is False or network_information_gain_reward_v387 is False:
                raise ValueError('dsdv anti-farm conflicts with an explicit disabled safety component')
            zhang_once_per_cell_v387=True
            network_information_gain_reward_v387=True
        if zhang_once_per_cell_v387 is None:
            # Production Neighbor82 must not reward repeated threshold crossings.
            # Historical Zhang-only recrossing is an explicit once_per_cell=False ablation.
            zhang_once_per_cell_v387=bool(neighbor82_v377 or dsdv_anti_farm_v394)
        if type(zhang_once_per_cell_v387) is not bool:
            raise ValueError('zhang_once_per_cell_v387 must be bool or None')
        if c3_gates_cognition_v401 is None:
            c3_gates_cognition_v401=bool(neighbor82_v377)
        if type(c3_gates_cognition_v401) is not bool or (c3_gates_cognition_v401 and not neighbor82_v377):
            raise ValueError('V401 strict C3 cognition requires explicit Neighbor82')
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
        # D1-03: Neighbor82 radio front-end has a physical 100mW maximum,
        # even when ACK is a fixed 2RF setting or the transmitter is the GCS.
        if neighbor82_v377 and (ack_power_w > .1 or gcs_hello_power_w > .1):
            raise ValueError("Neighbor82 RF contract: ACK/GCS HELLO power cannot exceed 0.1 W RF cap")
        if type(accel_energy_optin_v393) is not bool:
            raise ValueError('accel_energy_optin_v393 must be bool')
        # V395 Neighbor82 uses swept collision-risk penalties; the original
        # Zhang endpoint-only model remains accessible for DSDV/ablation.
        if swept_penalty_optin is None:
            swept_penalty_optin=bool(neighbor82_v377)
        if type(swept_penalty_optin) is not bool:
            raise ValueError('swept_penalty_optin must be bool or None')
        if not isinstance(envs,int) or envs<1:
            raise ValueError('Positive number of worlds required')
        if type(hello_frame_bytes) is not int or hello_frame_bytes not in (82,90,110):
            raise ValueError('hello_frame_bytes must be 82,90,110')
        if type(neighbor82_v377) is not bool or (hello_frame_bytes==82)!=neighbor82_v377:
            raise ValueError('V377 neighbor82 must be selected explicitly with 82B HELLO')
        if learned_ack_power_v392 is None:
            learned_ack_power_v392=bool(neighbor82_v377)
        if type(learned_ack_power_v392) is not bool:
            raise ValueError('learned_ack_power_v392 must be bool or None')
        # Same exact V364 production scenario arguments, isolated world type.
        p=make_world_params(envs=envs,steps=1000,seed=seed,device=device)  # preserve V399 default horizon
        p=replace(p,routing_profile=('neighbor82' if neighbor82_v377 else 'dsdv'),
            source_multichannel=source_multichannel,
            obs_schema_v2=True,enable_peer=True,
            enable_data_mule=True,decentralized_peer_select=True,
            zhang_max_fusion_v364=True,hello90_only_v369=(hello_frame_bytes==90),
            r_tp=0.0,  # V288 owns Zhang target-discovery credit.
            # Disable obsolete V79 GCS AoI bonus and FP rewards on V395 ONLY.
            # Historical DSDV90/110 ablations retain their inherited values.
            w_aoi=(0.0 if neighbor82_v377 else p.w_aoi),
            r_fp=(0.0 if neighbor82_v377 else p.r_fp),
            fp_hold=(0.0 if neighbor82_v377 else p.fp_hold),
            data_power_control_v343=True,radio_listen_energy_v345=enabled,
            neighbor82_v377=neighbor82_v377,
            c3_gates_cognition_v401=c3_gates_cognition_v401,
            # V401 strict GCS objective uses LIVE confirmation for termination.
            # Explicit legacy oracle keeps historical sticky confirmation.
            enable_tp_unlatch=bool(c3_gates_cognition_v401),
            zhang_once_per_cell_v387=zhang_once_per_cell_v387,
            network_information_gain_reward_v387=network_information_gain_reward_v387,
            dsdv_app_ack_priority_v388=dsdv_app_ack_priority_v388,
            coalesce_queued_app_ack_v388=coalesce_queued_app_ack_v388,
            accel_energy_optin_v393=accel_energy_optin_v393,
            swept_penalty_optin=swept_penalty_optin,
            ack_power_w_v373=float(ack_power_w),
            gcs_hello_power_w_v373=float(gcs_hello_power_w),
            radio_rx_power_w_v345=float(rx_power_w),radio_idle_power_w_v345=float(idle_power_w))
        p=apply_phy_optin_v411(p,source_dynamic_phy_v411,dynamic_phy_slices_v411)
        if max_events_per_step is not None:
            p=replace(p,max_events=max_events_per_step)
        # Track3: set horizon before creating/initializing any Warp buffers.
        if horizon is not None:
            if type(horizon) is not int or not 1<=horizon<=1000:
                raise ValueError('horizon must be integer [1, 1000]')
            p=replace(p,horizon=horizon)
        # Neighbor82 has its own declared, fail-closed scientific profile.
        # Frozen V336 YAML is kept immutable for source parity, but a user
        # must never unknowingly get SUM when actual Neighbor82 is MAX.
        if neighbor82_v377:
            from scripts.gpu.v395_active_config_contract import validate_v395_neighbor82_contract
            validate_v395_neighbor82_contract(p)
        # V369 applies the 90B / 110B radio mode BEFORE the initial 600ms
        # HELLO warmup. Therefore both modes start at episode ID 1 using
        # identical initial geometry/truth on the same seed.
        world=OneHopWorldV365(p,learned_ack_power_v392=learned_ack_power_v392)
        if neighbor82_v377:
            from scripts.gpu.v395_active_config_contract import validate_v395_neighbor82_runtime
            world.effective_contract_report_v405 = validate_v395_neighbor82_runtime(world)
        return world
else:
    class OneHopWorldV365:
        def __init__(self,*args,**kwargs):
            raise RuntimeError('OneHopWorld requires NVIDIA Warp')
    def make_one_hop_world_v365(*args,**kwargs):
        raise RuntimeError('OneHopWorld requires NVIDIA Warp')
