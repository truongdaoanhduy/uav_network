"""Exact clamped radio energy allocation for V386 Neighbor82 CPU training.

The radio kernel debits the funded battery amount; diagnostic requested TX
joules are *not* the same quantity near UAV exhaustion. All calculations are
per UAV until the final sum so one UAV cannot fund another UAV's reward.
"""
from __future__ import annotations
import numpy as np
import torch
from zhang_xue.gpu.state_v67 import wp


def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->dict:
    n,w=world.network.data,world.buffers
    radio=w['step_radio_energy_j'].numpy()[:,:6].astype(np.float64)
    us=n['tx_airtime'].numpy()[:,:6].astype(np.float64)
    hu=n['hello_tx_airtime_us'].numpy()[:,:6].astype(np.float64)
    du=n['data_tx_airtime_us'].numpy()[:,:6].astype(np.float64)
    other_us=us-hu-du
    if np.any(other_us < -2):raise RuntimeError('V386 negative ACK/other airtime')
    ack_us=np.maximum(0.,other_us)
    base_pa=float(world.pa_dc_w)
    base_rf=float(world.params.tx_power_w)
    h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
    d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
    # Kernel ack_tx_w_v383: zero/negative means inherit the baseline RF
    # power. Do not reinterpret zero as a request for zero-watt ACKs.
    ack_rf=float(ack_power_w) if float(ack_power_w)>0. else base_rf
    slope=float(world.pa_slope)
    a=np.maximum(0.,ack_us*1e-6*(base_pa+slope*(ack_rf-base_rf)))
    l=np.maximum(0.,n['radio_listen_energy_j'].numpy()[:,:6].astype(np.float64))
    if not getattr(world,'_actual_radio_v383',False):
        # Legacy mode uses a different debit path; do not pretend the V383
        # funded-radio ledger exists if its opt-in is disabled.
        radio=h+d+a+l
    if bool((~np.isfinite(radio)).any()) or bool((radio<-1e-6).any()):
        raise RuntimeError('V386 nonfinite/negative actual radio energy')
    if bool(((l-radio)>1e-4).any()):
        raise RuntimeError('V386 funded RX energy cannot exceed radio debit')
    # radio_listen_energy_j already reflects the funded pro-rata RX share.
    tx_funded=np.maximum(0.,radio-l)
    tx_nom=h+d+a
    tx_scale=np.divide(tx_funded,np.maximum(tx_nom,1e-30),out=np.zeros_like(tx_nom),where=tx_nom>0)
    if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
        raise RuntimeError('V386 radio TX ledger does not balance')
    hh,dd,aa=h*tx_scale,d*tx_scale,a*tx_scale
    # Never discard financed TX joules if the nominal split is zero because
    # there is an unaccounted frame. Such energy remains explicit/diagnostic.
    unattributed=np.where(tx_nom<=1e-10,tx_funded,0.)
    if bool((unattributed>1e-4).any()):
        raise RuntimeError('V387 paid radio joules without accounted HELLO/DATA/ACK airtime')
    post=w['battery'].numpy().astype(np.float64)
    retired=w['step_retired_writeoff_j'].numpy().astype(np.float64)
    drain=np.maximum(0.,np.asarray(battery_pre,dtype=np.float64)-post)
    prop=drain-radio-retired
    if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
    # Keep the signed diagnostic; expose bounded negative residuals separately
    # so summing many individually allowed FP32 errors cannot create a false
    # negative-flight abort. The per-UAV unfunded guard above is unchanged.
    flight_physical=float(np.maximum(prop,0.).sum())
    rounding=float(np.minimum(prop,0.).sum())
    return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
        listen_j=float(l.sum()),flight_j=float(prop.sum()),
        flight_physical_j=flight_physical,rounding_j=rounding,
        drain_j=float(drain.sum()),retired_j=float(retired.sum()),
        radio_per_uav=radio,ack_us=ack_us,hu=hu,du=du,us=us,
        funded_radio_j=float(radio.sum()),unattributed_radio_j=float(unattributed.sum()))


def funded_idle_baseline_v386(world,pre_active:torch.Tensor,idle_w:float)->torch.Tensor:
    """Only financially funded receiver-idle energy, never a per-team credit."""
    w,n=world.buffers,world.network.data
    funded=pre_active.detach().cpu().bool()
    if 'preflight_retire_v383' in w:
        funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
    tx_key='tx_union_airtime_us_v388' if world.network.dims.route_mode==2 else 'tx_airtime'
    tx_us=wp.to_torch(n[tx_key]).detach().cpu()[:,:6].float()
    non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
    decoded_s=torch.minimum(non_tx_s,torch.clamp(decoded_us*1e-6,min=0.))
    idle_exposure=float(idle_w)*non_tx_s
    rx_w=float(world.params.radio_rx_power_w_v345)
    requested_listen=idle_exposure+(rx_w-float(idle_w))*decoded_s
    funded_fraction=torch.where(requested_listen>0.,
        torch.clamp(listen/torch.clamp(requested_listen,min=1e-12),0.,1.),
        torch.zeros_like(listen))
    # A near-dead receiver funds RX and idle in the same proportion; the
    # unavoidable IDLE credit cannot refund the (RX-IDLE) decode premium.
    exempt=torch.where(funded,torch.minimum(listen,idle_exposure*funded_fraction),
                       torch.zeros_like(listen))
    failed=wp.to_torch(w['failed']).detach().cpu().bool()
    return torch.where(failed,torch.zeros_like(exempt.sum(-1)),exempt.sum(-1))
