"""V276 GPU falsification probes: exact V275 kernels, evidence only; no MDP edits."""
from __future__ import annotations
import json, math, argparse, traceback
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import compute_dirty_dest_v67, inject_v67
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67, compute_channel_gain_v67_np
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79
from zhang_xue.belief.dempster_shafer import counts_to_canonical_ds_stable
from zhang_xue.gpu.layout_v67 import K_V67

@wp.kernel
def _mass_probe(result: wp.array2d(dtype=wp.float32)):
    i=wp.tid()
    p=float(i//10)
    n=float(i%10)
    m=_ds_v79(p,n,-1.6094379124341003,-1.6094379124341003)
    result[i,0]=m[0]
    result[i,1]=m[1]
    result[i,2]=m[2]

def _set(net,name,idx,value):
    a=net.data[name].numpy()
    a[idx]=value
    wp.copy(net.data[name],wp.array(a,dtype=net.data[name].dtype,device=net.device))

def probe_pending(device):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device=device)
    _set(net,'ledger_gen',(0,0,0,350),23)
    _set(net,'ledger_pos',(0,0,0,350),2)
    wp.launch(compute_dirty_dest_v67,(1,6,7),inputs=[net.state,net.dims],device=device)
    before=int(net.data['dirty_dest'].numpy()[0,0,6])
    _set(net,'pending_valid',(0,0,5),1)
    _set(net,'pending_expiry',(0,0,5),10_000_000)
    observations=[]
    for now in [0,5_000_000,9_999_999,10_000_000]:
        _set(net,'now',(0,),now)
        wp.launch(compute_dirty_dest_v67,(1,6,7),inputs=[net.state,net.dims],device=device)
        observations.append({'now_us':now,'dirty_gcs':int(net.data['dirty_dest'].numpy()[0,0,6])})
    assert before==1 and [x['dirty_gcs'] for x in observations]==[0,0,0,1]
    return dict(initial_dirty=before,lost_ack_custody_timeline=observations, scope='one (source UAV,destination GCS) pending slot; not all forwarding', claim='CONFIRMED_10_S_GATE')

def probe_priority(device):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device=device)
    gen=net.data['ledger_gen'].numpy()
    gen[0,0,0,0:80]=np.arange(1,81,dtype=np.int16)
    wp.copy(net.data['ledger_gen'],wp.array(gen,dtype=wp.int16,device=device))
    pos=net.data['ledger_pos'].numpy()
    pos[0,0,0,0:80]=2
    wp.copy(net.data['ledger_pos'],wp.array(pos,dtype=wp.uint16,device=device))
    dst=np.full((1,6),-1,np.int32)
    dst[0,0]=6
    wp.launch(inject_v67,(1,6),inputs=[net.state,net.dims,wp.array(dst,dtype=wp.int32,device=device)],device=device)
    cnt=int(net.data['pending_entries'].numpy()[0,0,5])
    valid=int(net.data['pending_valid'].numpy()[0,0,5])
    words=net.data['pending_word0'].numpy()[0,0,5,:cnt]
    if net.dims.scalable_wire: ids=((words>>5)&0xfff).astype(int)
    else:ids=((words>>3)&0x1ff).astype(int)
    assert cnt==int(K_V67)==62 and valid==1
    assert ids.tolist()==list(range(62))
    expected=np.arange(79,79-cnt,-1).tolist()
    return dict(dirty_count=80,packet_limit=cnt,gpu_first_8_cell_ids=ids[:8].tolist(),gpu_last_8_cell_ids=ids[-8:].tolist(),newest_first_reference_first_8=expected[:8],generation_range_sent=[int(gen[0,0,0,i]) for i in (int(ids[0]),int(ids[-1]))],claim='CONFIRMED_CPU_GPU_PRIORITY_DIFFERENCE')

def probe_ds(device):
    out=wp.zeros((100,3),dtype=wp.float32,device=device)
    wp.launch(_mass_probe,100,inputs=[out],device=device)
    actual=out.numpy()
    err=0.
    mis=[]
    redundant=0
    for p in range(10):
        for n in range(10):
            row=p*10+n
            exp=counts_to_canonical_ds_stable(p,n,.8,.8)
            err=max(err,float(np.max(np.abs(actual[row]-np.array(exp)))))
            t=bool(float(actual[row,0])>=.9 and float(actual[row,2])<=.2)
            d=p-n>=2
            if t!=d:mis.append((p,n,actual[row].tolist()))
            if float(actual[row,0])>=.9 and float(actual[row,2])>.2:redundant+=1
    assert err<2e-6 and not mis and redundant==0
    return dict(num_gpu_cases=100,max_absolute_cpu_gpu_mass_difference=err,diff_ge_2_rule_mismatches=mis,uncertainty_ceiling_blocked_when_target_prob_ge_09=redundant,claim='CONFIRMED_FOR_THIS_CONFIG')

def probe_phy(device):
    p=np.array([[[200.,500.,50.],[800.,500.,50.],[0.,0.,0.]]],np.float32)
    building=np.array([[500.,500.,50.,-45.,110.]],np.float32)
    bo=np.empty((0,3),np.int32)
    alive=np.ones((1,3),np.uint8)
    out={}
    for mode,code in [('rooftop_knife_edge',3),('rf_opaque',2)]:
        gain=wp.zeros((1,3,3),dtype=wp.float32,device=device)
        # Use the exact physical backend kernel with the code from the V269 physics test.
        wp.launch(compute_channel_gain_v67,(1,3),inputs=[
            wp.array(p,dtype=wp.float32,device=device),
            wp.array(alive,dtype=wp.uint8,device=device),
            wp.array(building,dtype=wp.float32,device=device),
            wp.array(bo,dtype=wp.int32,device=device),gain,
            3,1,0,0,20,50.,code,12.,0,1,2],device=device)
        actual=float(gain.numpy()[0,0,1])
        ref=float(compute_channel_gain_v67_np(p,building,bo,0,20,50.,alive,obstacle_model=mode)[0,0,1])
        assert np.isclose(actual,ref,rtol=3e-4,atol=1e-21),(mode,actual,ref)
        snr=0.1*actual/4.38957709293155e-13
        out[mode]={'gain':actual,'cpu_gain':ref,'snr_db':10*math.log10(snr) if snr>0 else None,'eligible_6db':bool(snr>=10**.6)}
    assert out['rooftop_knife_edge']['gain']>0.
    return dict(blocking_roof=building.tolist(),links=out,claim='ROOFTOP_GAIN_NOT_EXACTLY_OPAQUE_BUT_MAY_BE_BELOW_RX_THRESHOLD')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--out',default='/tmp/v276_claim_probe_cuda.json')
    args=parser.parse_args()
    report={'model':'UAV_NETWORK_V275_H1000', 'device':args.device, 'results':{}}
    for name,fun in [('pending_ack',probe_pending),('payload_order',probe_priority),('ds_mass',probe_ds),('rooftop_link',probe_phy)]:
        try:
            result=fun(args.device)
            report['results'][name]={'status':'PASS','data':result}
            print('PASS',name,json.dumps(result,sort_keys=True),flush=True)
        except Exception as exc:
            report['results'][name]={'status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()}
            print('ERROR',name,type(exc).__name__,str(exc),flush=True)
    with open(args.out,'w') as f:json.dump(report,f,indent=2,allow_nan=False)
    print('OUTPUT',args.out,flush=True)
    if any(p['status']!='PASS' for p in report['results'].values()):raise SystemExit(3)

if __name__=='__main__':
    main()
