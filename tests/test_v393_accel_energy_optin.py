"""V393 optional Zhang force acceleration flight-energy parity against local CPU model."""
import math
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.mobility.rotary_energy import (
 zeng_propulsion_power_w,zeng_propulsion_power_with_accel_w)
from zhang_xue.gpu.kernels.propulsion_energy_v393 import _zeng_accel_power_w_v393


@wp.kernel
def accel_power_samples_v393(prev:wp.array2d(dtype=wp.float32),
                                  next_v:wp.array2d(dtype=wp.float32),
                                  result:wp.array(dtype=wp.float32)):
    k=wp.tid()
    result[k]=_zeng_accel_power_w_v393(prev[k,0],prev[k,1],next_v[k,0],next_v[k,1],1.)


def test_accel_energy_warp_matches_authoritative_cpu_function_8_motion_cases():
    cases=[((0.,0.),(0.,0.)),((0.,0.),(8.,0.)),((10.,0.),(18.,0.)),
           ((20.,0.),(12.,0.)),((20.,0.),(20.,8.)),((32.,0.),(40.,0.)),
           ((-10.,10.),(-2.,10.)),((10.,15.),(7.,8.))]
    prev=torch.tensor([a for a,b in cases],dtype=torch.float32)
    new=torch.tensor([b for a,b in cases],dtype=torch.float32)
    got=wp.zeros(len(cases),dtype=wp.float32,device='cpu')
    wp.launch(accel_power_samples_v393,dim=len(cases),inputs=[wp.from_torch(prev),wp.from_torch(new),got],device='cpu')
    for k,(a,b) in enumerate(cases):
        expect=zeng_propulsion_power_with_accel_w(a,b)
        assert float(got.numpy()[k])==pytest.approx(expect,rel=2.e-4,abs=.015)


def test_optin_world_trains_same_network_commands_but_more_real_flight_cost():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    base=dict(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    normal=make_one_hop_world_v365(**base)
    accelerated=make_one_hop_world_v365(**base,accel_energy_optin_v393=True)
    assert normal.params.accel_energy_optin_v393 is False
    assert accelerated.params.accel_energy_optin_v393 is True
    assert normal.full_step_reserve_j<accelerated.full_step_reserve_j
    before=normal.buffers['battery'].numpy().copy()
    np.testing.assert_array_equal(before,accelerated.buffers['battery'].numpy())
    vel_old=normal.buffers['velocities'].numpy().copy()
    # Same XY commands, same seed; no learned power or ACK power difference.
    act=wp.from_torch(torch.full((1,6,2),.35,dtype=torch.float32))
    dest=wp.from_torch(torch.zeros((1,6),dtype=torch.int32))
    power=torch.full((1,6),.1,dtype=torch.float32)
    normal.step_radio_power(act,dest,power,power)
    accelerated.step_radio_power(act,dest,power,power)
    np.testing.assert_allclose(normal.buffers['velocities'].numpy(),accelerated.buffers['velocities'].numpy(),rtol=0,atol=0)
    np.testing.assert_allclose(normal.network.data['stats_retry'].numpy(),accelerated.network.data['stats_retry'].numpy(),rtol=0,atol=0)
    new=normal.buffers['velocities'].numpy()
    p0=normal.buffers['battery'].numpy()
    p1=accelerated.buffers['battery'].numpy()
    diff=p0-p1
    assert diff.max()>0, diff
    for u in range(6):
        oracle=zeng_propulsion_power_with_accel_w(vel_old[0,u],new[0,u]) - zeng_propulsion_power_w(float(np.linalg.norm(new[0,u])))
        assert float(diff[0,u])==pytest.approx(oracle,rel=.015,abs=.15),(u,diff[0,u],oracle)


def test_invalid_accel_flag_type_fails_closed():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    with pytest.raises(ValueError,match='accel_energy_optin_v393'):
        make_one_hop_world_v365(envs=1,accel_energy_optin_v393=1)


def test_fp32_trainer_accel_optin_both_ack_policies_real_cpu():
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    args=dict(envs=2,steps=7,seed=44,batch_size=4,learning_starts_transitions=4,
              updates_per_step=1,replay_capacity=64,epsilon=.3,
              neighbor82_v377=True,hello_frame_bytes=82,actor_obs_mode='compact90',
              power_mode='learned_both',max_learned_power_w=.1,learner_device='cpu')
    for ack in ('fixed','learned'):
        base=run_one_hop_cpu_v365(**args,ack_power_mode=ack)
        accel=run_one_hop_cpu_v365(**args,ack_power_mode=ack,accel_energy_optin_v393=True)
        assert base['accel_energy_optin_v393'] is False
        assert accel['accel_energy_optin_v393'] is True
        assert accel['training_updates']==base['training_updates']==6
        assert accel['mac_overflow_worlds']==base['mac_overflow_worlds']==0
        assert accel['energy_flight_j']>base['energy_flight_j']
        assert accel['max_p_data_setting_w']<=.100001 and accel['max_p_hello_setting_w']<=.100001


def test_accel_preflight_reserve_is_conservative_for_feasible_velocity_changes():
    from zhang_xue.mobility.rotary_energy import accel_full_step_reserve_v393_j,rf_pa_dc_power_w
    vmax=40.;amax=8.;dt=1.;p_rf=.1
    reserve=accel_full_step_reserve_v393_j(vmax,amax,dt,p_rf)
    for v0 in np.linspace(0.,vmax,17):
        for dv in np.linspace(-amax,amax,17):
            v1=v0+dv
            if not 0<=v1<=vmax:continue
            p=zeng_propulsion_power_with_accel_w((v0,0),(v1,0),dt)
            assert reserve>=(p+15.+rf_pa_dc_power_w(p_rf))*dt
    assert reserve>0
    with pytest.raises(ValueError):
        accel_full_step_reserve_v393_j(40.,8.,0.,.1)


def test_accel_energy_direct_params_require_explicit_no_shield():
    from dataclasses import replace
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    with pytest.raises(ValueError,match='Zhang no-shield'):
        replace(w.params,zhang_reward_no_shield=False,accel_energy_optin_v393=True).validate()
