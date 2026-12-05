"""Isolated GPU i.i.d false alarm stress test; not a claim of actual mission FP count."""
from __future__ import annotations
import argparse,json,numpy as np,warp as wp
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79
@wp.kernel
def _fp_ever(out:wp.array2d(dtype=wp.uint8),visits:int,seed:int):
    e,c=wp.tid()
    state=wp.rand_init(seed,e*4096+c)
    p=float(0.0)
    n=float(0.0)
    alarm=wp.uint8(0)
    for t in range(visits):
        v=wp.randf(state)
        if v<0.1:
            p+=1.0
        else:
            n+=1.0
        m=_ds_v79(p,n,-1.6094379124341003,-1.6094379124341003)
        if m[0]>=0.9 and m[2]<=0.2:
            alarm=wp.uint8(1)
            break
    out[e,c]=alarm

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--device',default='cuda:0')
    a.add_argument('--envs',type=int,default=512)
    a.add_argument('--cells',type=int,default=360)
    a.add_argument('--seed',type=int,default=44)
    a.add_argument('--output',default='/tmp/v276_fp_iid_gpu.json')
    x=a.parse_args()
    out=wp.zeros((x.envs,x.cells),dtype=wp.uint8,device=x.device)
    data=[]
    for visits in [2,4,8,16,32,64,128]:
        wp.launch(_fp_ever,(x.envs,x.cells),inputs=[out,visits,x.seed],device=x.device)
        arr=out.numpy().sum(axis=1)
        result={'visits_per_non_target_cell':visits,'mean_FP_ever_per_world':float(arr.mean()),'std_FP_per_world':float(arr.std()),'min':int(arr.min()),'max':int(arr.max()),'fraction_worlds_any_FP':float(np.mean(arr>0))}
        data.append(result)
        print('GPU_FP',result,flush=True)
    j={'experiment':'iid Pfalse=0.10 per sample, independent 360 non-target cells x512 worlds; DS m_f=m_e=.8 confirm=.9 ceiling=.2; cumulative EVER false positives','IMPORTANT':'isolated math stress test, not V275 actual UAV mission, no geometry/routing, no actual FPs claimed','seed':x.seed,'device':x.device,'n_worlds':x.envs,'n_negative_cells_per_world':x.cells,'eventual_upper_expected':x.cells*(.1/.9)**2,'results':data}
    with open(x.output,'w') as f:json.dump(j,f,indent=2)
if __name__=='__main__':main()
