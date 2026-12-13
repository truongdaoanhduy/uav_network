"""Opt-in Zhang Eq.(27)/(28) analog atop V287, preserving GCS/AoI and Eq.(29-32) penalties.

Eq.(27): r_cognition = omega1 * SUM_c (U[c,t-1] - U[c,t]); not first_visit or
minimum-ever uncertainty. Eq.(28): omega2 for any upward m(F) crossing tau,
independent of simulator truth and not delayed until GCS delivery.

The team belief is computed from each UAV's *self-origin* DS evidence ledger.
This is a GLOBAL cooperative training reward (Zhang assumed real-time sharing),
not a local Actor observation; intermittent network still governs delivery.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79
from zhang_xue.gpu.kernels.mission_v79_fusion_v395 import _fuse_uq88_v364

OMEGA1_V288 = 30.0
OMEGA2_V288 = 10.0
NUM_CELLS = 400
N_UAV = 6

if HAS_WARP:
    @wp.kernel
    def _clear_zhang_reward_v288(mask: wp.array(dtype=wp.uint8),
                                prev_u: wp.array2d(dtype=wp.float32),
                                above: wp.array2d(dtype=wp.uint8),
                                deltas: wp.array2d(dtype=wp.float32),
                                crossed: wp.array2d(dtype=wp.uint8)):
        e,c=wp.tid()
        if mask[e]!=wp.uint8(0):
            prev_u[e,c]=1.0
            above[e,c]=wp.uint8(0)
            deltas[e,c]=0.0
            crossed[e,c]=wp.uint8(0)

    @wp.kernel
    def _reset_zhang_reward_diagnostics_v288(mask:wp.array(dtype=wp.uint8),
                                              cognitive:wp.array(dtype=wp.float32),
                                              discovery:wp.array(dtype=wp.float32),
                                              events:wp.array(dtype=wp.int32)):
        e=wp.tid()
        if mask[e]!=wp.uint8(0):
            cognitive[e]=0.0
            discovery[e]=0.0
            events[e]=0

    @wp.kernel
    def _compute_zhang_reward_v288(net:NetworkBuffersV67,
            truth:wp.array2d(dtype=wp.uint8),ever_tp:wp.array2d(dtype=wp.uint8),
            step:wp.array(dtype=wp.int32),
            prev_u:wp.array2d(dtype=wp.float32),above:wp.array2d(dtype=wp.uint8),
            deltas:wp.array2d(dtype=wp.float32),crossings:wp.array2d(dtype=wp.uint8),
            blocked:wp.array(dtype=wp.uint8),failed:wp.array(dtype=wp.uint8),
            logmf:wp.float64,logme:wp.float64,eta:float,threshold:float,
            uncertainty_ceiling:float,zhang_max:int,static_raw_count:int,once_per_cell:int,
            require_truth:int,enforce_c3:int,split_c3_reward:int,c3_gates_cognition:int):
        e,c=wp.tid()
        deltas[e,c]=0.0
        crossings[e,c]=wp.uint8(0)
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        t=int(step[e])
        # Zhang local team cognition is independent of GCS delivery latency.
        # A blackout may delay verification, but local sensing still reduces U.
        p=float(0.0)
        n=float(0.0)
        for u in range(N_UAV):
            if net.ledger_gen[e,u,u,c]<0:
                continue
            if static_raw_count!=0:
                plus=float(net.ledger_pos[e,u,u,c])
                minus=float(net.ledger_neg[e,u,u,c])
            else:
                age=wp.max(0.0,float(t-int(net.ledger_gen[e,u,u,c])))
                weight=wp.exp(-eta*age)*(1.0/256.0)
                plus=float(net.ledger_pos[e,u,u,c])*weight
                minus=float(net.ledger_neg[e,u,u,c])*weight
            if zhang_max!=0:
                p=wp.max(p,plus)
                n=wp.max(n,minus)
            else:
                p+=plus
                n+=minus
        ds_local=_ds_v79(p,n,logmf,logme)
        # Xue C3 is a target VERIFICATION precondition, not cognition gating
        # for the V395 Neighbor82 production reward. Frozen legacy V345/V288
        # ablations (non-Neighbor82) keep their original GCS-cognition switch.
        ds_verify=ds_local
        if enforce_c3!=0:
            ds_verify=_fuse_uq88_v364(net,e,6,c,t,logmf,logme,eta,static_raw_count,zhang_max)
        ds_cognitive=ds_local
        if enforce_c3!=0 and (split_c3_reward==0 or c3_gates_cognition!=0):
            ds_cognitive=ds_verify
        # Xue Eq.(12) marks a confirmed target completed for the search
        # objective. The GCS may still receive its newer observations, but
        # strict-C3 cannot farm repeated r1 as certainty approaches 1.
        # The FIRST crossing still pays full Zhang r1+r2 (above==0).
        completed=(c3_gates_cognition!=0 and
                   ever_tp[e,c]!=wp.uint8(0) and above[e,c]!=wp.uint8(0))
        deltas[e,c]=0.0 if completed else prev_u[e,c]-ds_cognitive[2]
        prev_u[e,c]=ds_cognitive[2]
        eligible=(truth[e,c]!=wp.uint8(0)) if require_truth!=0 else True
        found=eligible and ds_verify[0]>=threshold
        if uncertainty_ceiling<1.0:
            found=found and ds_verify[2]<=uncertainty_ceiling
        if found and above[e,c]==wp.uint8(0):
            crossings[e,c]=wp.uint8(1)
        if once_per_cell!=0:
            if found:above[e,c]=wp.uint8(1)
        else:
            above[e,c]=wp.uint8(1) if found else wp.uint8(0)

    @wp.kernel
    def _reduce_zhang_reward_v288(
        deltas: wp.array2d(dtype=wp.float32),
        crossings: wp.array2d(dtype=wp.uint8),
        reward: wp.array(dtype=wp.float32),
        components: wp.array2d(dtype=wp.float32),
        cognitive: wp.array(dtype=wp.float32),
        discovery: wp.array(dtype=wp.float32),
        num_crossings: wp.array(dtype=wp.int32),
        blocked: wp.array(dtype=wp.uint8),
        failed: wp.array(dtype=wp.uint8),
        omega1:float,omega2:float,discovery_is_gcs:int,
    ):
        e=wp.tid()
        cognitive[e]=0.0
        discovery[e]=0.0
        num_crossings[e]=0
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        delta=float(0.0)
        k=int(0)
        for c in range(NUM_CELLS):
            delta+=deltas[e,c]
            k+=int(crossings[e,c])
        r1=omega1*delta
        r2=omega2*float(k)
        cognitive[e]=r1
        discovery[e]=r2
        num_crossings[e]=k
        reward[e]+=r1+r2
        # Preserve eight-component ABI and reward sum. Local cognition stays
        # in component 0; verified discovery belongs to the GCS ledger under C3.
        components[e,0]+=r1
        if discovery_is_gcs!=0:
            components[e,1]+=r2
        else:
            components[e,0]+=r2


def apply_zhang_reward_v288(world):
    """Run both CUDA/CPU Warp kernels: per-cell DS then per-world reduction."""
    b=world.buffers
    use_fp32=bool(world.logmf==world.logme)
    if use_fp32:
        from zhang_xue.gpu.kernels.ds_fp32_reward_v404 import _compute_zhang_reward_fp32_v404
    kernel=(_compute_zhang_reward_fp32_v404 if use_fp32 else _compute_zhang_reward_v288)
    if (getattr(world.params,'c3_gates_cognition_v401',False) and
            'gcs_tp_active_pre_reward_v407' in b):
        if not getattr(world,'_gcs_ds_cache_prepared_for_apply_v407',False):
            # Standalone callers may invoke apply_zhang_reward_v288 directly
            # without V80.step(). Prime the same cache/snapshot in that case.
            if use_fp32:
                from zhang_xue.gpu.gcs_ds_cache_v407 import prepare_gcs_ds_cache_v407
                world._launch(prepare_gcs_ds_cache_v407,(world.envs,NUM_CELLS),[
                    world.network.state,b['episode_step'],b['gcs_tp_active'],
                    b['gcs_tp_active_pre_reward_v407'],b['gcs_ds_cache_v407'],
                    float(world.logmf),float(world.params.ds_aoi_eta),
                    int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364)])
            else:
                from zhang_xue.gpu.gcs_ds_cache_v407 import snapshot_gcs_tp_v407
                world._launch(snapshot_gcs_tp_v407,(world.envs,NUM_CELLS),[
                    b['gcs_tp_active'],b['gcs_tp_active_pre_reward_v407']])
        world._gcs_ds_cache_prepared_for_apply_v407=False
    world._launch(kernel,(world.envs,NUM_CELLS),[
        world.network.state,b['truth'],
        (b['gcs_tp_active_pre_reward_v407'] if (world.params.c3_gates_cognition_v401 and 'gcs_tp_active_pre_reward_v407' in b) else (b['gcs_tp_active'] if world.params.c3_gates_cognition_v401 else b['gcs_tp'])),
        b['episode_step'],b['v288_prev_ignorance'],b['v288_was_above'],
        b['v288_u_delta'],b['v288_crossed'],b['post_step_blocked'],b['failed'],
        *([float(world.logmf)] if use_fp32 else [float(world.logmf),float(world.logme)]),
        float(world.params.ds_aoi_eta),float(world.params.confirm_th),
        float(world.params.ds_uncertainty_ceiling),int(world.params.zhang_max_fusion_v364),int(world.params.static_raw_count),
        int(world.params.zhang_once_per_cell_v387),int(world.params.zhang_require_truth_v395),
        int(world.params.enforce_xue_blackout_c3_v395),
        int(world.params.neighbor82_v377),
        int(getattr(world.params,'c3_gates_cognition_v401',False)),
        *([b.get('gcs_ds_cache_v407',b['obs']),int(bool(world.params.c3_gates_cognition_v401 and
             'gcs_ds_cache_v407' in b))] if use_fp32 else [])])
    world._launch(_reduce_zhang_reward_v288,world.envs,[
        b['v288_u_delta'],b['v288_crossed'],b['reward'],b['reward_components'],
        b['v288_cognitive_bonus'],b['v288_discovery_bonus'],b['v288_discoveries'],
        b['post_step_blocked'],b['failed'],OMEGA1_V288,OMEGA2_V288,
        int(world.params.enforce_xue_blackout_c3_v395 and world.params.neighbor82_v377)])


class WarpParallelMissionV288(WarpParallelMissionV80):
    """V287 geometry+movement, Zhang reward analog without changing V287 world."""
    def __init__(self,params):
        if (not params.zhang_reward_no_shield or not params.zhang_force_action
            or params.exploration_reward_mode!='ds_ignorance' or params.w_loc_team!=0.
            or params.r_tp!=0.0):
            raise ValueError('V288 locks no shield, Zhang force, and disables legacy cognitive reward')
        super().__init__(params)

    def _configure_before_initial_reset(self) -> None:
        super()._configure_before_initial_reset()
        dims=(self.envs,NUM_CELLS)
        self.buffers['v288_prev_ignorance']=wp.full(dims,1.0,dtype=wp.float32,device=self.device)
        self.buffers['gcs_ds_cache_v407']=wp.zeros((self.envs,NUM_CELLS,3),dtype=wp.float32,device=self.device)
        self.buffers['gcs_tp_active_pre_reward_v407']=wp.zeros(dims,dtype=wp.uint8,device=self.device)
        self.buffers['v288_was_above']=wp.zeros(dims,dtype=wp.uint8,device=self.device)
        self.buffers['v288_u_delta']=wp.zeros(dims,dtype=wp.float32,device=self.device)
        self.buffers['v288_crossed']=wp.zeros(dims,dtype=wp.uint8,device=self.device)
        self.buffers['v288_cognitive_bonus']=wp.zeros(self.envs,dtype=wp.float32,device=self.device)
        self.buffers['v288_discovery_bonus']=wp.zeros(self.envs,dtype=wp.float32,device=self.device)
        self.buffers['v288_discoveries']=wp.zeros(self.envs,dtype=wp.int32,device=self.device)

    def _reset_with_device_mask(self,done_wp):
        if 'v288_was_above' in self.buffers:
            self._launch(_clear_zhang_reward_v288,(self.envs,NUM_CELLS),[
                done_wp,self.buffers['v288_prev_ignorance'],self.buffers['v288_was_above'],
                self.buffers['v288_u_delta'],self.buffers['v288_crossed']])
            self._launch(_reset_zhang_reward_diagnostics_v288,self.envs,[
                done_wp,self.buffers['v288_cognitive_bonus'],
                self.buffers['v288_discovery_bonus'],self.buffers['v288_discoveries']])
        return super()._reset_with_device_mask(done_wp)

    def step(self,continuous,discrete):
        observation=super().step(continuous,discrete)
        apply_zhang_reward_v288(self)
        return observation
