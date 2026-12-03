#!/usr/bin/env python3
"""Generate 2D visualization from REAL Warp V231.reset buffers, never a mock generator.

Run from repo root: PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" \
 python scripts/gpu/visualize_v231_blackout_resets.py --seed 44

The script creates one 2x2 PNG and a JSON snapshot of exactly the sampled
positions/target locations/buildings/no-network regions used by Warp CPU.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Patch
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {
    'circle': 'scenario_v231_random_building_blackout_radii.yaml',
    'manhattan': 'scenario_v231_manhattan_comparison.yaml',
}


def snapshot(world, mode: str) -> dict:
    truth=world.buffers['truth'].numpy()[0]
    target_ids=np.flatnonzero(truth)
    buildings=world.build_wp.numpy()[:10].copy()
    blackouts=world.blackout_wp.numpy()[:5].copy()
    pos=world.buffers['positions'].numpy()[0].copy()
    errors=world.buffers['geometry_error'].numpy().copy()
    assert not errors.any(), f'Warp geometry generation failed: {errors}'
    assert len(target_ids)==25 and len(buildings)==10 and len(blackouts)==5
    assert np.all(pos[6]==0), f'GCS moved: {pos[6]}'
    assert np.all(buildings[:,3]==75)
    assert len(set(tuple(v[:2]) for v in blackouts))==5
    return {
        'blackout_shape':mode,
        'episode_id':int(world.buffers['episode_id'].numpy()[0]),
        'buildings':buildings.tolist(),
        'blackouts':blackouts.tolist(),
        'target_cells':target_ids.astype(int).tolist(),
        'uav_positions':pos[:6].tolist(),
        'gcs_position':pos[6].tolist(),
        'seed':int(world.params.seed),
        'source':'actual WarpParallelMissionV80 buffers after reset() on Warp CPU',
    }


def plot(ax, s):
    mode=s['blackout_shape']
    ax.set_xlim(0,1000);ax.set_ylim(0,1000)
    ax.set_aspect('equal',adjustable='box')
    ax.set_xticks(np.arange(0,1001,100));ax.set_yticks(np.arange(0,1001,100))
    ax.set_xticks(np.arange(0,1001,50),minor=True);ax.set_yticks(np.arange(0,1001,50),minor=True)
    ax.grid(which='major',alpha=0.25,linewidth=0.7)
    ax.grid(which='minor',alpha=0.10,linewidth=0.4)
    ax.set_axisbelow(True)
    # Actual continuous shape or exact Manhattan union of grid cells.
    if mode=='circle':
        for ix,iy,r in s['blackouts']:
            cx=(ix+0.5)*50;cy=(iy+0.5)*50
            ax.add_patch(Circle((cx,cy),r*50,facecolor='#2B8DE0',alpha=0.22,edgecolor='none',zorder=2))
            ax.add_patch(Circle((cx,cy),r*50,facecolor='none',edgecolor='#2769A4',lw=1.5,ls='--',zorder=3))
    else:
        mask=np.zeros((20,20),bool)
        for ix,iy,r in s['blackouts']:
            for cy in range(20):
                for cx in range(20):
                    if abs(cx-ix)+abs(cy-iy)<=r:
                        mask[cy,cx]=True
        for iy,ix in np.argwhere(mask):
            ax.add_patch(Rectangle((ix*50,iy*50),50,50,facecolor='#2B8DE0',alpha=0.28,edgecolor='none',zorder=2))
        # staircase boundary from exact occupied cells, no continuous diamond assumption
        for iy,ix in np.argwhere(mask):
            x=ix*50;y=iy*50
            if iy==0 or not mask[iy-1,ix]:ax.plot([x,x+50],[y,y],c='#2769A4',lw=1.15,zorder=3)
            if iy==19 or not mask[iy+1,ix]:ax.plot([x,x+50],[y+50,y+50],c='#2769A4',lw=1.15,zorder=3)
            if ix==0 or not mask[iy,ix-1]:ax.plot([x,x],[y,y+50],c='#2769A4',lw=1.15,zorder=3)
            if ix==19 or not mask[iy,ix+1]:ax.plot([x+50,x+50],[y,y+50],c='#2769A4',lw=1.15,zorder=3)
    for ix,iy,r in s['blackouts']:
        cx=(ix+0.5)*50;cy=(iy+0.5)*50
        ax.scatter([cx],[cy],marker='.',s=10,c='#2056A3',zorder=5)
    for x,y,r,h in s['buildings']:
        ax.add_patch(Circle((x,y),r,edgecolor='#C05B13',facecolor='#E28F3C',alpha=0.65,lw=1.3,zorder=5))
    targets=np.asarray(s['target_cells'],int)
    tx=(targets%20+0.5)*50;ty=(targets//20+0.5)*50
    ax.scatter(tx,ty,marker='x',s=34,lw=1.6,c='#BA2138',zorder=7)
    uu=np.asarray(s['uav_positions'],float)
    ax.scatter(uu[:,0],uu[:,1],marker='^',s=88,c='#0E7E55',edgecolor='white',linewidth=0.8,zorder=8)
    for i,(x,y,_) in enumerate(uu):
        ax.annotate(str(i+1),(x,y),xytext=(0,9),textcoords='offset points',ha='center',va='bottom',fontsize=8,color='#086844',fontweight='bold',zorder=9)
    gx,gy,_=s['gcs_position']
    ax.scatter([gx],[gy],marker='*',s=180,c='#151515',edgecolor='white',linewidth=0.5,clip_on=False,zorder=9)
    ax.annotate('GCS',(gx,gy),xytext=(7,8),textcoords='offset points',fontsize=9,fontweight='bold',zorder=10)
    title=f"{'CIRCLE / Euclidean' if mode=='circle' else 'MANHATTAN / grid'}    |    Episode {s['episode_id']}"
    ax.set_title(title,fontweight='bold',fontsize=12,pad=9)
    ax.set_xlabel('X (m)',fontsize=9);ax.set_ylabel('Y (m)',fontsize=9)
    ax.tick_params(labelsize=8)
    return len(targets)


def run(seed:int,output:Path):
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80, GPUWorldV80Params
    scenarios={}
    for mode,filename in CONFIGS.items():
        cfg=ROOT/'research/zhang_xue/configs'/filename
        params=GPUWorldV80Params.from_yaml(cfg,envs=1,device='cpu',seed=seed)
        world=WarpParallelMissionV80(params)
        a=snapshot(world,mode)
        # REAL selective reset all worlds in this demo: episode_id increments.
        world.reset(done=np.array([1],dtype=np.uint8))
        b=snapshot(world,mode)
        assert b['episode_id']==a['episode_id']+1
        assert a['buildings']!=b['buildings']
        assert a['target_cells']!=b['target_cells']
        assert a['blackouts']!=b['blackouts']
        assert a['uav_positions']==b['uav_positions']
        assert a['gcs_position']==b['gcs_position']
        scenarios[mode]=[a,b]
    fig, axes=plt.subplots(2,2,figsize=(15.5,15.6),layout='constrained')
    fig.suptitle(f'Actual Warp V231 reset snapshots  |  seed {seed}  |  1 km x 1 km',fontsize=17,fontweight='bold')
    for i in range(2):
        for j,mode in enumerate(['circle','manhattan']):
            plot(axes[i,j],scenarios[mode][i])
    legends=[
        Patch(facecolor='#2B8DE0',alpha=0.32,label='No-network (5 randomized regions)'),
        Patch(facecolor='#E28F3C',edgecolor='#C05B13',label='Buildings (10 randomized cylinders)'),
        Line2D([],[],ls='none',marker='x',c='#BA2138',label='Static targets (25 randomized cells)'),
        Line2D([],[],ls='none',marker='^',c='#0E7E55',label='6 UAV spawns (fixed, z=50m)'),
        Line2D([],[],ls='none',marker='*',c='#151515',label='GCS (fixed at 0,0,0)'),
    ]
    fig.legend(handles=legends,loc='lower center',bbox_to_anchor=(0.5,-0.005),ncols=3,fontsize=11,frameon=False)
    fig.savefig(output,dpi=150,bbox_inches='tight',pad_inches=0.2,facecolor='white')
    plt.close(fig)
    data_path=output.with_suffix('.json')
    data_path.write_text(json.dumps({'seed':seed,'scenarios':scenarios},indent=2),encoding='utf-8')
    print('PNG='+str(output));print('JSON='+str(data_path))
    for mode,ls in scenarios.items():
        for s in ls:
            print(f"{mode} episode={s['episode_id']} targets={len(s['target_cells'])} buildings={len(s['buildings'])} blackouts={len(s['blackouts'])} first_bld={s['buildings'][0]} first_bo={s['blackouts'][0]}")
    return scenarios

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=44)
    ap.add_argument('--output',type=Path,default=ROOT/'docs/v231_random_sizes/actual_warp_v231_reset_modes_seed44.png')
    a=ap.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run(a.seed,a.output)
