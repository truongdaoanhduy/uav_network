"""Per-UAV funded radio energy ledger, device-resident until scalar reporting.

Runtime energy and reward tensors remain on their Warp/Torch world device.
Numerical diagnostics retain float64 on CPU to resolve tiny Kahan residuals;
CUDA uses float32 to avoid low-throughput consumer GPU FP64. These diagnostic
casts do not change the simulator's FP32 state or actor/critic training.
"""
from __future__ import annotations
import torch
from zhang_xue.gpu.state_v67 import wp


def decompose_step_energy_v386(world,battery_pre,ack_power_w:float,*,battery_comp_pre=None)->dict:
    n,w=world.network.data,world.buffers
    n_uav=int(world.network.dims.n_uav)
    device=wp.to_torch(w['battery']).device
    dtype=torch.float32 if device.type=='cuda' else torch.float64
    def t(arr):
        return wp.to_torch(arr)[:,:n_uav].to(dtype=dtype)
    radio=t(w['step_radio_energy_j'])
    us=t(n['tx_airtime'])
    hu=t(n['hello_tx_airtime_us'])
    du=t(n['data_tx_airtime_us'])
    other_us=us-hu-du
    ack_us=torch.clamp(other_us,min=0.)
    base_pa=float(world.pa_dc_w)
    base_rf=float(world.params.tx_power_w)
    h=torch.clamp(hu*1.e-6*base_pa+t(n['hello_extra_energy_j']),min=0.)
    d=torch.clamp(du*1.e-6*base_pa+t(n['data_extra_energy_j']),min=0.)
    dims_ack=float(world.network.dims.ack_tx_power_w)
    ack_rf=dims_ack if dims_ack>0. else base_rf
    if ack_power_w is not None and world.network.dims.ack_power_control_v392==0:
        supplied=float(ack_power_w) if float(ack_power_w)>0. else base_rf
        if abs(supplied-ack_rf)>1.e-6:
            raise ValueError(f'Caller ack_power_w={supplied} disagrees with dims.ack_tx_power_w={ack_rf}')
    if world.network.dims.ack_power_control_v392!=0:
        a=torch.clamp(ack_us*1.e-6*base_pa+t(n['ack_extra_energy_j_v392']),min=0.)
    else:
        a=torch.clamp(ack_us*1.e-6*(base_pa+float(world.pa_slope)*(ack_rf-base_rf)),min=0.)
    l=torch.clamp(t(n['radio_listen_energy_j']),min=0.)
    if not getattr(world,'_actual_radio_v383',False):
        radio=h+d+a+l
    tx_funded=torch.clamp(radio-l,min=0.)
    tx_nom=h+d+a
    classified=tx_nom>1.e-10
    tx_scale=torch.where(classified,tx_funded/torch.clamp(tx_nom,min=1.e-10),torch.zeros_like(tx_nom))
    hh,dd,aa=h*tx_scale,d*tx_scale,a*tx_scale
    unattributed=torch.where(classified,torch.zeros_like(tx_funded),tx_funded)
    post=t(w['battery'])
    retired=t(w['step_retired_writeoff_j'])
    before=torch.as_tensor(battery_pre,device=device,dtype=dtype)[:,:n_uav]
    drain=torch.clamp(before-post,min=0.)
    prop=drain-radio-retired
    checked=prop
    if battery_comp_pre is not None and getattr(world,'_actual_radio_v383',False):
        comp_post=t(w['battery_comp'])
        comp_before=torch.as_tensor(battery_comp_pre,device=device,dtype=dtype)[:,:n_uav]
        # When exhausted, Kahan compensation was retired; do not resurrect it.
        checked=prop+torch.where(post>0.,comp_post-comp_before,torch.zeros_like(post))
    guards=torch.stack((
        (other_us < 0.).any(),
        ((~torch.isfinite(radio)) | (radio < -1.e-6)).any(),
        (l-radio>1.e-4).any(),
        (tx_scale>1.+1.e-3).any(),
        (unattributed>1.e-4).any(),
        ((~torch.isfinite(checked)) | (checked < -2.e-3)).any(),
    )).cpu().tolist()
    if guards[0]: raise RuntimeError('V386 negative ACK/other airtime')
    if guards[1]: raise RuntimeError('V386 nonfinite/negative actual radio energy')
    if guards[2]: raise RuntimeError('V386 funded RX energy cannot exceed radio debit')
    if guards[3]: raise RuntimeError('V386 radio TX ledger does not balance')
    if guards[4]: raise RuntimeError('V387 paid radio joules without accounted HELLO/DATA/ACK airtime')
    if guards[5]: raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={float(checked.min())}')
    physical=torch.clamp(checked,min=0.).sum()
    prop_sum=prop.sum()
    scalars=torch.stack((
        hh.sum(),dd.sum(),aa.sum(),l.sum(),prop_sum,physical,prop_sum-physical,
        drain.sum(),retired.sum(),radio.sum(),unattributed.sum(),
        ack_us.sum(),hu.sum(),du.sum(),us.sum(),
    )).cpu().tolist()
    return dict(
        hello_j=scalars[0],data_j=scalars[1],ack_j=scalars[2],
        listen_j=scalars[3],flight_j=scalars[4],flight_physical_j=scalars[5],
        rounding_j=scalars[6],drain_j=scalars[7],retired_j=scalars[8],
        radio_per_uav=radio.to(dtype=torch.float32),
        ack_us=ack_us,hu=hu,du=du,us=us,
        ack_us_sum=scalars[11],hu_sum=scalars[12],du_sum=scalars[13],us_sum=scalars[14],
        funded_radio_j=scalars[9],unattributed_radio_j=scalars[10],
    )


def funded_idle_baseline_v386(world,pre_active:torch.Tensor,idle_w:float)->torch.Tensor:
    """Funded RX-idle exemption without implicit CUDA→CPU tensor copies."""
    w,n=world.buffers,world.network.data
    nu=int(world.network.dims.n_uav)
    listen=wp.to_torch(n['radio_listen_energy_j'])[:,:nu].to(torch.float32)
    dev=listen.device
    funded=pre_active.detach().to(device=dev,dtype=torch.bool)
    if 'preflight_retire_v383' in w:
        funded=funded & (wp.to_torch(w['preflight_retire_v383'])[:,:nu]==0)
    tx_key='tx_union_airtime_us_v388' if world.network.dims.route_mode==2 else 'tx_airtime'
    tx_us=wp.to_torch(n[tx_key])[:,:nu].to(torch.float32)
    non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1.e-6,min=0.)
    decoded_us=wp.to_torch(n['rx_decoded_airtime_us'])[:,:nu].to(torch.float32)
    decoded_s=torch.minimum(non_tx_s,torch.clamp(decoded_us*1.e-6,min=0.))
    idle_exposure=float(idle_w)*non_tx_s
    rx_w=float(world.params.radio_rx_power_w_v345)
    requested=idle_exposure+(rx_w-float(idle_w))*decoded_s
    fraction=torch.where(requested>0.,torch.clamp(listen/torch.clamp(requested,min=1.e-12),0.,1.),torch.zeros_like(listen))
    exempt=torch.where(funded,torch.minimum(listen,idle_exposure*fraction),torch.zeros_like(listen))
    failed=wp.to_torch(w['failed']).bool()
    return torch.where(failed,torch.zeros_like(exempt.sum(-1)),exempt.sum(-1))
