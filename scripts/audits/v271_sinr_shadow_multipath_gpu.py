"""Experimental V271: rooftop + shadowing + Rician/Rayleigh multipath in existing SINR MAC.

NOT a reproduction of Lim et al.'s closed-form lognormal/GBP approximation.
Their article's abstract motivates the model components; our numerical
coefficients are illustrative sensitivity assumptions, NOT paper parameters.
This is an isolated runtime subclass, not a modification of V267 production PHY.

Base channel gain is the V270 geometry-aware rooftop model. Only its per-link
power gain is multiplied. The original IEEE 802.11 DCF MAC already includes
co-channel interference, noise, CCA and MAC retries; do not duplicate them.

Shadowing: independent zero-mean Gaussian per undirected link, held across
one entire episode (fixed receiver/transmitter labels; NOT spatially consistent
as UAVs move). sigma LoS=2dB, NLoS=6dB. This is a *sensitivity test*, not a
calibrated shadow field. LoS vs NLoS proxy: rooftop extra loss >3dB.

Multipath: power-normalized Rician LoS K=10 linear (10dB); NLoS K=0
(Rayleigh); independent symmetric link draws once per 1s PHY update,
coherent within each 1s MAC event window. No phase coherence across ticks.

Experimental seed/scene controlled; oracle controller KNOWS target truth.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import warp as wp

MODES=('base','shadow','multipath','full')
RADIOS=7
G0_1M=(299_792_458.0/(4.0*math.pi*2.4e9))**2
LNP10_DIV10=math.log(10.0)/10.0


def symmetric_normals(rng: np.random.Generator, envs: int) -> np.ndarray:
    """One independent standard normal per unordered radio link; both directions equal."""
    ix=np.triu_indices(RADIOS,1)
    out=np.zeros((envs,RADIOS,RADIOS),dtype=np.float32)
    z=rng.standard_normal((envs,len(ix[0]))).astype(np.float32)
    out[:,ix[0],ix[1]]=z
    out[:,ix[1],ix[0]]=z
    return out


def rician_power(xi:np.ndarray,xq:np.ndarray,k_linear:float) -> np.ndarray:
    """Normalized complex Rician channel power |h|^2; Rayleigh if K=0."""
    k=float(k_linear)
    real=math.sqrt(k/(k+1.0))+np.asarray(xi)*math.sqrt(1.0/(2.0*(k+1.0)))
    imag=np.asarray(xq)*math.sqrt(1.0/(2.0*(k+1.0)))
    return real*real+imag*imag


@wp.kernel
def multiply_rooftop_gain_v271(
    gains:wp.array3d(dtype=wp.float32),
    positions:wp.array3d(dtype=wp.float32),
    sh:wp.array3d(dtype=wp.float32),
    xi:wp.array3d(dtype=wp.float32),
    xq:wp.array3d(dtype=wp.float32),
    failed:wp.array(dtype=wp.uint8),
    has_failed:wp.int32,
    mode_shadow:wp.int32,
    mode_fade:wp.int32,
):
    e,i,j=wp.tid()
    if i==j or (has_failed==1 and failed[e]!=wp.uint8(0)):
        return
    g=gains[e,i,j]
    if g<=0.0:
        return  # preserve blackout, dead radio, diagonal, and zero link exactly
    dx=positions[e,j,0]-positions[e,i,0]
    dy=positions[e,j,1]-positions[e,i,1]
    dz=positions[e,j,2]-positions[e,i,2]
    d=wp.max(1.0,wp.sqrt(dx*dx+dy*dy+dz*dz))
    fs_gain=float(G0_1M)/(d*d)
    # Diffraction loss >3dB acts as a geometry-aware NLoS proxy.
    nlos=1 if g/fs_gain<0.5011872336272722 else 0
    factor=float(1.0)
    if mode_shadow!=0:
        sigma=float(6.0) if nlos!=0 else float(2.0)
        factor=wp.exp(float(LNP10_DIV10)*sigma*sh[e,i,j])
    if mode_fade!=0:
        k=float(0.0) if nlos!=0 else float(10.0)
        direct=wp.sqrt(k/(k+1.0))
        scatter=wp.sqrt(1.0/(2.0*(k+1.0)))
        re=direct+scatter*xi[e,i,j]
        im=scatter*xq[e,i,j]
        factor=factor*(re*re+im*im)
    gains[e,i,j]=g*factor


def attach_shadow_multipath_world(mode:str, seed:int):
    """Context-free factory; caller must restore the original class after run."""
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80 as Original
    if mode=='base':return Original
    if mode not in MODES:raise ValueError(mode)

    class ExperimentWorld(Original):
        def __init__(self,params):
            self._v271_ready=False
            super().__init__(params)
            self._v271_rng_sh=np.random.default_rng(271_000+seed)
            self._v271_rng_fade=np.random.default_rng(271_900+seed)
            self._v271_sh=wp.array(symmetric_normals(self._v271_rng_sh,self.envs),dtype=wp.float32,device=self.device)
            blank=np.zeros((self.envs,RADIOS,RADIOS),dtype=np.float32)
            self._v271_xi=wp.array(blank,dtype=wp.float32,device=self.device)
            self._v271_xq=wp.array(blank,dtype=wp.float32,device=self.device)
            self._v271_mode=mode
            self._v271_ready=True
            self._update_phy()

        def _update_phy(self,failed=None):
            super()._update_phy(failed)
            if not self._v271_ready:
                return
            if self._v271_mode in ('multipath','full'):
                r=symmetric_normals(self._v271_rng_fade,self.envs)
                q=symmetric_normals(self._v271_rng_fade,self.envs)
                wp.copy(self._v271_xi,wp.array(r,dtype=wp.float32,device=self.device))
                wp.copy(self._v271_xq,wp.array(q,dtype=wp.float32,device=self.device))
            wp.launch(multiply_rooftop_gain_v271,
                      dim=(self.envs,RADIOS,RADIOS),
                      inputs=[self.network.data['gain'],self.buffers['positions'],
                              self._v271_sh,self._v271_xi,self._v271_xq,
                              self.buffers['post_step_blocked'],int(failed is not None),
                              int(self._v271_mode in ('shadow','full')),
                              int(self._v271_mode in ('multipath','full'))],device=self.device)
    return ExperimentWorld


def run_trial(mode,seed,envs,steps,return_home,scenario,device,out):
    import zhang_xue.gpu.mission_v80 as world_mod
    import scripts.audits.v268_oracle_route_gpu as oracle
    if mode not in MODES:raise ValueError(mode)
    original=world_mod.WarpParallelMissionV80
    cls=attach_shadow_multipath_world(mode,seed)
    assert world_mod.WarpParallelMissionV80 is original
    try:
        world_mod.WarpParallelMissionV80=cls
        return oracle.run(envs,seed,steps,scenario,device,7.,str(out),return_home=return_home)
    finally:
        world_mod.WarpParallelMissionV80=original


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=MODES,required=True)
    ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--envs',type=int,default=16)
    ap.add_argument('--steps',type=int,default=600)
    ap.add_argument('--return-home',action='store_true')
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--scenario',default='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    p=GPUWorldV80Params.from_yaml(a.scenario,envs=a.envs,seed=a.seed,device=a.device)
    if p.obstacle_model!='rooftop_knife_edge':raise ValueError('V271 only extends rooftop model')
    report=run_trial(a.mode,a.seed,a.envs,a.steps,a.return_home,a.scenario,a.device,a.output)
    finish=report['progress'][-1]
    print('V271_RESULT',json.dumps(dict(mode=a.mode,seed=a.seed,envs=a.envs,
          return_home=a.return_home,steps=finish['tick'],
          target_seen=finish['mean_target_cells_sensed'],
          gcs_confirmed=finish['mean_gcs_confirmed'],
          worlds_full40=finish['all40_gcs_worlds'],
          failed=finish['failed'],geometry=finish['geometry'],overflow=finish['overflow'])),flush=True)


if __name__=='__main__':main()
