"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *

class WarpCheckpointMixinV414:
    @torch.no_grad()
    def state_dict(self) -> Dict[str, Any]:
        """Export complete Warp world + adapter prior state for exact resume (T3-LIMIT-06)."""
        with self._warp_scope():
            if hasattr(self.world, "export_state_dict"):
                world_state = {"mode": "export_state_dict", "data": self.world.export_state_dict()}
            else:
                from scripts.gpu.one_hop_checkpoint_v383 import world_arrays

                world_state = {
                    "mode": "world_arrays",
                    "data": {
                        k: self.wp.to_torch(v).detach().cpu().clone()
                        for k, v in world_arrays(self.world).items()
                    },
                }
        return {
            "schema": "V395_WARP_ADAPTER_STATE",
            "num_envs": self.num_envs,
            "learned_ack_power_v392": self.learned_ack_power_v392,
            "obs_schema_v404": self.obs_schema_v404,
            "reward_mode": self.reward_mode,
            "effective_runtime_overrides_v405": dict(getattr(self.world, "effective_contract_report_v405", {}).get("v405_executed_overrides", {})),
            "world_state": world_state,
            "prior_hello": self.prior_hello.detach().cpu().clone(),
            "prior_data": self.prior_data.detach().cpu().clone(),
            "prior_ack": self.prior_ack.detach().cpu().clone() if self.prior_ack is not None else None,
            "prev_retry": self._prev_retry.detach().cpu().clone(),
        }


    def validate_state_dict(self,state):
        from baselines_clean.warp_checkpoint_validation_v416 import validate_warp_adapter_state_v416
        validate_warp_adapter_state_v416(self,state)

    @torch.no_grad()
    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore complete Warp world + adapter prior state (fail-closed)."""
        self.validate_state_dict(state)
        if state.get("schema") != "V395_WARP_ADAPTER_STATE":
            raise ValueError("WarpOneHopZeroSyncAdapter checkpoint schema mismatch.")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("WarpOneHopZeroSyncAdapter num_envs mismatch.")
        if bool(state.get("learned_ack_power_v392", False)) != bool(self.learned_ack_power_v392):
            raise ValueError("WarpOneHopZeroSyncAdapter learned_ack_power_v392 mismatch.")
        if state.get("obs_schema_v404","v395_91d")!=self.obs_schema_v404:
            raise ValueError("Warp adapter 91D/92D schema cannot be cross-loaded")
        if state.get("reward_mode") != self.reward_mode:
            raise ValueError("Warp adapter reward_mode mismatch or missing in legacy checkpoint")
        active_overrides=getattr(self.world, "effective_contract_report_v405", {}).get("v405_executed_overrides")
        if state.get("effective_runtime_overrides_v405") != active_overrides:
            saved_overrides=state.get("effective_runtime_overrides_v405")
            differences=(sorted(k for k in set(saved_overrides)|set(active_overrides)
                if saved_overrides.get(k)!=active_overrides.get(k))
                if isinstance(saved_overrides,dict) and isinstance(active_overrides,dict)
                else ['missing runtime contract'])
            raise ValueError("Warp adapter active Neighbor82 scientific runtime contract mismatch at "
                + ', '.join(differences))

        ws = state["world_state"]
        with self._warp_scope():
            if ws["mode"] == "export_state_dict" and hasattr(self.world, "load_state_dict"):
                self.world.load_state_dict(ws["data"])
            else:
                from scripts.gpu.one_hop_checkpoint_v383 import world_arrays, is_ephemeral_world_key

                dst_map = world_arrays(self.world)
                src_map = {k:v for k,v in ws["data"].items() if not is_ephemeral_world_key(k)}
                if set(src_map.keys()) != set(dst_map.keys()):
                    raise ValueError("Warp world_arrays keys mismatch on resume.")
                # Pre-validate every shape/dtype before touching world buffers.
                for k, dst_wp in dst_map.items():
                    src_t=src_map[k]
                    if not isinstance(src_t, torch.Tensor):
                        raise ValueError(f"Warp array {k} is not a tensor")
                    src_np=src_t.detach().cpu().numpy()
                    if tuple(src_np.shape)!=tuple(dst_wp.shape) or src_np.dtype!=np.dtype(self.wp.dtype_to_numpy(dst_wp.dtype)):
                        raise ValueError(f"Warp array {k} checkpoint shape/dtype mismatch")
                for k, dst_wp in dst_map.items():
                    src_t=src_map[k].detach()
                    if src_t.dtype in (torch.uint16,torch.uint32,torch.uint64):
                        dst_wp.assign(src_t.cpu().numpy())
                    else:
                        self.wp.copy(dst_wp, self.wp.from_torch(src_t.to(device=self.device).contiguous()))
                self.world._gcs_ds_cache_prepared_for_apply_v407 = False
                for ek, ev in self.world.buffers.items():
                    if isinstance(ev, self.wp.array) and is_ephemeral_world_key(ek):
                        ev.zero_()
                for attr in list(vars(self.world)):
                    if is_ephemeral_world_key(attr) and isinstance(getattr(self.world, attr, None), self.wp.array):
                        delattr(self.world, attr)

        self.prior_hello.copy_(state["prior_hello"].to(self.device))
        self.prior_data.copy_(state["prior_data"].to(self.device))
        if self.prior_ack is not None and state.get("prior_ack") is not None:
            self.prior_ack.copy_(state["prior_ack"].to(self.device))
        self._prev_retry.copy_(state["prev_retry"].to(self.device))
        self._fresh_from_init = False
