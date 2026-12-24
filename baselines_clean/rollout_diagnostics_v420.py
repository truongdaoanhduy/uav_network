"""Passive pre-reset diagnostics. Components 0/1 already include Zhang bonuses.

Reward terms retain the production eight-component ABI. Named cognition and
novel-discovery values are subcomponents, never added again to the reward sum.
Network counter increments are differenced before auto-reset clears counters.
"""
from __future__ import annotations
import torch
from zhang_xue.gpu.state_v67 import wp

REWARD_NAMES=('local_ds_cognition','gcs_ds_discovery','new_false_positive',
              'held_false_positive','failure_and_safety','blocked_motion','radio_airtime','aoi')
NET_COUNTERS={'retry':'stats_retry','drop':'stats_drop','ttl':'stats_ttl','loop':'stats_loop',
              'mac_ack':'stats_mac_ack','gcs_arrivals':'stats_gcs','gcs_hops':'stats_gcs_hops_v312',
              'peer':'stats_peer','e2e_ack':'stats_e2e',
              'retransmit_started':'stats_retransmit_started_v393',
              'ack_phy_ok':'source_direct_ack_phy_ok','ack_phy_fail':'source_direct_ack_phy_fail',
              'gcs_requested':'pdr_gcs_requested','gcs_admitted':'pdr_gcs_admitted',
              'gcs_offered':'pdr_gcs_offered','gcs_received':'pdr_gcs_received',
              'control_generated':'stats_control_generated_v312',
              'gcs_delay_us':'stats_gcs_delivery_delay_us_v312','gcs_bits':'stats_gcs_delivery_bits_v312'}
from baselines_clean.network_metrics_v425 import resolve_steady_state_start_s

STEADY_STATE_NET_COUNTERS=('gcs_offered','gcs_received','gcs_arrivals','gcs_delay_us','gcs_hops')
INFO_KEYS=('aoi','alive_count','energy_j','battery_delta_j','retirement_writeoff_j',
           'radio_energy_j','avoidable_radio_j','gcs_tx_count','gcs_information_gain')
ENV_DIAGNOSTICS=tuple('reward_'+k for k in REWARD_NAMES)+(
    'reward_component_residual','reward_cognitive_subcomponent','reward_discovery_subcomponent',
    'uav_uav_collision_events','obstacle_collision_events','oob_events','battery_empty_uavs',
    'gcs_false_positive_cells','terminal_unsafe','terminal_battery_empty','terminal_success',
    'terminal_horizon','terminal_mac_overflow',
    'local_any_uav_true_targets','local_uav_uncertainty_sum_mean','local_gcs_target_gap',
    'reward_live_confirmation_adjustment','live_confirmation_drop_events','live_confirmation_reacquired_events',
)+tuple('net_'+k+'_events' for k in NET_COUNTERS)+tuple('net_ss_'+k+'_events' for k in STEADY_STATE_NET_COUNTERS)+tuple('env_'+k for k in INFO_KEYS)


class RolloutDiagnosticsV420:
    def __init__(self,env,*,wrap_reset=False):
        self.env=env;self.world=env.world;self.values={};self.previous={}
        self.original=None;self.wrapped=self._capture_then_reset
        self.ds=wp.zeros((self.world.envs,3),dtype=wp.float32,device=self.world.device)
        if wrap_reset:
            self.original=self.world.auto_reset_gpu
            self.world.auto_reset_gpu=self.wrapped

    @torch.no_grad()
    def capture(self,terminal_mask=None):
        b=self.world.buffers;net=self.world.network.state
        components=wp.to_torch(b['reward_components'])
        values={'reward_'+key:components[:,i] for i,key in enumerate(REWARD_NAMES)}
        values['reward_component_residual']=wp.to_torch(b['reward'])-components.sum(-1)
        for field,key in [('v288_cognitive_bonus','reward_cognitive_subcomponent'),
                          ('v288_discovery_bonus','reward_discovery_subcomponent')]:
            if field in b:values[key]=wp.to_torch(b[field])
        for field,key in (('live_confirm_adjust_v421','reward_live_confirmation_adjustment'),
                          ('live_confirm_drops_v421','live_confirmation_drop_events'),
                          ('live_confirm_reacq_v421','live_confirmation_reacquired_events')):
            if field in b:values[key]=wp.to_torch(b[field]).float()
        violations=wp.to_torch(b['zhang_violations'])
        for i,key in enumerate(('obstacle_collision_events','uav_uav_collision_events','oob_events')):
            values[key]=violations[:,i].float()
        values['gcs_false_positive_cells']=wp.to_torch(b['gcs_fp_ever']).float().sum(-1)
        values['battery_empty_uavs']=(wp.to_torch(b['battery'])<=0).float().sum(-1)
        reason=wp.to_torch(b['termination_reason']).to(torch.int32)
        for bit,key in ((1,'unsafe'),(2,'battery_empty'),(4,'success'),(8,'horizon'),(16,'mac_overflow')):
            values['terminal_'+key]=((reason&bit)!=0).float()
        selected=b['done'] if terminal_mask is None else terminal_mask
        done=wp.to_torch(selected).bool()
        self.terminal_mask=done.clone()
        from baselines_clean.terminal_ds_diagnostics_v420 import capture_ds_gap_v420
        w=self.world;p=w.params
        w._launch(capture_ds_gap_v420,w.envs,[net,selected,b['episode_step'],b['truth'],self.ds,
            float(w.logmf),float(p.ds_aoi_eta),int(p.static_raw_count),int(p.zhang_max_fusion_v364),
            float(p.confirm_th),float(p.ds_uncertainty_ceiling)])
        ds=wp.to_torch(self.ds)
        for i,key in enumerate(('local_any_uav_true_targets','local_uav_uncertainty_sum_mean','local_gcs_target_gap')):
            values[key]=torch.where(done,ds[:,i],torch.zeros_like(ds[:,i]))
        for key,attr in NET_COUNTERS.items():
            now=wp.to_torch(getattr(net,attr)).to(torch.int64)
            old=self.previous.get(key)
            delta=now if old is None else now-old
            values['net_'+key+'_events']=delta.to(torch.float64) if key=='gcs_delay_us' else delta.float()
            self.previous[key]=torch.where(done,torch.zeros_like(now),now).clone()
        # Post-takeoff steady-state window: t in (ss_start_s, T], where T = horizon * dt_s
        # and ss_start_s is derived dynamically from launch-ring kinematics on world.params.
        ep_step=wp.to_torch(b['episode_step']).to(torch.float32)
        dt_s=float(getattr(p,'dt_s',1.0))
        ss_start_s=resolve_steady_state_start_s(p)
        steady=(ep_step*dt_s)>(ss_start_s+1e-6)
        for key in STEADY_STATE_NET_COUNTERS:
            src=values['net_'+key+'_events']
            values['net_ss_'+key+'_events']=torch.where(steady,src,0.0)
        # Copies own storage: the caller resets the original Warp buffers next.
        self.values={k:v.detach().clone() for k,v in values.items()}
        return self.values

    def _capture_then_reset(self):
        self.capture()
        return self.original()

    @torch.no_grad()
    def step_values(self,info):
        return {**self.values,**{'env_'+k:info[k].detach() for k in INFO_KEYS if k in info}}

    def close(self):
        if self.original is not None and self.world.auto_reset_gpu is self.wrapped:
            self.world.auto_reset_gpu=self.original
