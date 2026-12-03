#!/usr/bin/env python3
"""Two actual Warp CPU reset snapshots for V233, with launch quarter-disk overlay."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import numpy as np
from scripts.gpu.visualize_v231_blackout_resets import plot, snapshot

ROOT = Path(__file__).resolve().parents[2]
YAML = ROOT / 'research/zhang_xue/configs/scenario_v233_direct_xy_gcs_200m.yaml'


def main(output: Path,seed: int) -> None:
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    world=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(YAML,envs=1,device='cpu',seed=seed))
    ep1=snapshot(world,'circle')
    world.reset(done=np.ones(1,dtype=np.uint8))
    ep2=snapshot(world,'circle')
    assert ep1['uav_positions']!=ep2['uav_positions']
    assert ep1['buildings']!=ep2['buildings']
    assert ep1['target_cells']!=ep2['target_cells']
    assert ep1['gcs_position']==ep2['gcs_position']==[0.,0.,0.]
    fig,axes=plt.subplots(1,2,figsize=(15.2,8.1),layout='constrained')
    fig.suptitle('V233 - random GCS launch (quarter disk R=200m) | actual Warp CPU reset | seed '+str(seed),fontsize=15,fontweight='bold')
    for ax,s in zip(axes,(ep1,ep2)):
        plot(ax,s)
        ax.add_patch(Wedge((0,0),200,0,90,facecolor='#25AA58',edgecolor='#068346',alpha=.10,lw=2,ls='--',zorder=1))
        ax.add_patch(Wedge((0,0),200,0,90,facecolor='none',edgecolor='#068346',alpha=.85,lw=2,ls='--',zorder=7))
        xy=np.asarray(s['uav_positions'],dtype=float)[:,:2]
        for i in range(6):
            for j in range(i):
                assert np.linalg.norm(xy[i]-xy[j])>50.
        assert np.all(np.linalg.norm(xy,axis=1)<=200.00001)
        ax.text(232,54,'green arc: max 200 m launch area',fontsize=9,color='#067F41')
    output.parent.mkdir(exist_ok=True,parents=True)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles=[Patch(facecolor='#2B8DE0',alpha=.35,edgecolor='#2769A4',label='Blue = no-network / blackout (r=100–200 m)'),
             Patch(facecolor='#E28F3C',edgecolor='#C05B13',label='Orange = buildings (r=30–60 m)'),
             Line2D([],[],ls='none',marker='x',c='#BA2138',label='Red X = 25 random targets'),
             Line2D([],[],ls='none',marker='^',c='#0E7E55',label='Green triangle = UAV spawn'),
             Line2D([],[],ls='none',marker='*',c='#151515',label='Black star = GCS')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.035),ncols=3,fontsize=11,frameon=False)
    fig.savefig(output,dpi=155,facecolor='white',bbox_inches='tight',pad_inches=.23)
    plt.close(fig)
    data={'seed':seed,'scenario':str(YAML.relative_to(ROOT)),'launch_area':{'center_xy_m':[0,0],'radius_m':200.0,'sector_deg':[0,90],'min_pair_m':50.0,'min_wall_m':10.0},'episodes':[ep1,ep2]}
    output.with_suffix('.json').write_text(json.dumps(data,indent=2))
    print('PNG',output,'JSON',output.with_suffix('.json'))
    for s in (ep1,ep2):
        print('episode',s['episode_id'],'spawn XY',[[round(x,2),round(y,2)] for x,y,z in s['uav_positions']])


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--seed',type=int,default=44)
    a.add_argument('--output',type=Path,default=ROOT/'docs/v233_gcs_launch/actual_warp_v233_two_resets_seed44.png')
    args=a.parse_args()
    main(args.output,args.seed)
