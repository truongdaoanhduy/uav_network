#!/usr/bin/env python3
"""Render real Warp resets as JSON and 2D geometry, including explicit roofs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle,Patch,Rectangle,Wedge
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
YAML=ROOT/'research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml'


def snapshot(w) -> dict:
    targets=np.flatnonzero(w.buffers['truth'].numpy()[0])
    b=w.build_wp.numpy()[:15].copy()
    bo=w.blackout_wp.numpy()[:7].copy()
    pos=w.buffers['positions'].numpy()[0]
    legal=w.buffers['target_legal_mask'].numpy()[0]
    assert len(targets)==30 and b.shape in ((15,4), (15,5)) and (b[:,3]<0).all()
    assert len(bo)==7 and (pos[6]==0).all()
    assert not w.buffers['failed'].numpy().any()
    for c in targets:
        assert bool(legal[c])
    # Percentage of map covered by 7 disjoint circular blackouts using a 5m raster.
    xx=(np.arange(200,dtype=float)+.5)*5
    yy=xx
    grid_x,grid_y=np.meshgrid(xx,yy)
    affected=np.zeros_like(grid_x,dtype=bool)
    for ix,iy,r in bo:
        affected |= (grid_x-((ix+.5)*50))**2+(grid_y-((iy+.5)*50))**2 <= float(r)**2
    blackout_area_pct=float(affected.mean()*100.)
    from zhang_xue.environment.rect_geometry_v234 import rectangle_height_m
    return dict(episode_id=int(w.buffers['episode_id'].numpy()[0]),
                buildings_tagged=b.tolist(),building_footprints=[dict(cx_m=float(row[0]),cy_m=float(row[1]),
                width_m=float(2*row[2]),length_m=float(-2*row[3]),height_m=rectangle_height_m(row)) for row in b],
                blackout_regions=[dict(cx_m=float((ix+.5)*50),cy_m=float((iy+.5)*50),radius_m=float(r)) for ix,iy,r in bo],
                blackout_encoded=bo.tolist(),target_cells=targets.astype(int).tolist(),
                uav_positions=pos[:6].tolist(),gcs_position=pos[6].tolist(),
                number_legal_target_cells=int(legal.sum()),
                blackout_area_fraction_estimate_pct=blackout_area_pct,
                building_area_sum_m2=float(np.sum(4*b[:,2]*(-b[:,3]))),
                source=f'WarpParallelMissionV80.reset actual state buffers on CPU, seed={w.params.seed}')


def render_subplot(ax,s):
    ax.set_xlim(0,1000);ax.set_ylim(0,1000)
    ax.set_aspect('equal')
    ax.set_xticks(range(0,1001,100));ax.set_yticks(range(0,1001,100))
    ax.set_xticks(range(0,1001,50),minor=True);ax.set_yticks(range(0,1001,50),minor=True)
    ax.grid(which='major',alpha=.23,lw=.8)
    ax.grid(which='minor',alpha=.09,lw=.5)
    ax.set_axisbelow(True)
    # Draw actual radial no-network geometry from V242 buffer.
    for region in s['blackout_regions']:
        x,y,r=region['cx_m'],region['cy_m'],region['radius_m']
        ax.add_patch(Circle((x,y),r,facecolor='#8EC8F0',alpha=.32,lw=0,zorder=1))
        ax.add_patch(Circle((x,y),r,facecolor='none',edgecolor='#2379BD',lw=1.25,ls='--',zorder=2))
        ax.plot([x],[y],'.',ms=2.7,color='#1D5D94',zorder=3)
    # Draw actual cuboid footprints: unrotated random rectangles.
    for b in s['building_footprints']:
        ax.add_patch(Rectangle((b['cx_m']-b['width_m']/2,b['cy_m']-b['length_m']/2),
                     b['width_m'],b['length_m'],facecolor='#F3A25F',edgecolor='#B75C1D',
                     lw=1.35,alpha=.84,zorder=4))
    ids=np.asarray(s['target_cells'],dtype=np.int32)
    ax.scatter((ids%20+.5)*50,(ids//20+.5)*50,marker='x',s=31,c='#C02842',
               lw=1.7,zorder=6)
    ax.add_patch(Wedge((0,0),201,0,90,facecolor='#ED6479',edgecolor='none',alpha=.08,zorder=.5))
    ax.add_patch(Wedge((0,0),201,0,90,facecolor='none',edgecolor='#A22444',lw=1.7,ls=':',zorder=7))
    ax.add_patch(Wedge((0,0),150,0,90,facecolor='#50CB89',edgecolor='none',alpha=.09,zorder=.5))
    ax.add_patch(Wedge((0,0),150,0,90,facecolor='none',edgecolor='#078B48',lw=1.7,ls='--',zorder=7))
    u=np.asarray(s['uav_positions'])
    ax.scatter(u[:,0],u[:,1],s=95,marker='^',c='#119354',edgecolor='white',lw=.7,zorder=8)
    for i,(x,y,z) in enumerate(u):
        ax.annotate(str(i+1),(x,y),xytext=(0,10),textcoords='offset points',ha='center',
                    color='#0A6B3A',fontsize=8,fontweight='bold',zorder=8)
    ax.scatter([0],[0],s=185,marker='*',c='#111827',edgecolor='white',lw=.5,clip_on=False,zorder=9)
    ax.annotate('GCS',(0,0),xytext=(5,8),textcoords='offset points',fontsize=9,fontweight='bold')
    ax.set_title(f"Episode {s['episode_id']}   |   30 targets   •   15 rectangles   •   7 radio blackouts",fontsize=10.4,fontweight='bold',pad=8)
    ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)')
    ax.tick_params(labelsize=8.5)
    ax.text(490,45,f"Blackout coverage ≈ {s['blackout_area_fraction_estimate_pct']:.1f}%",fontsize=9,
            bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=3))


def run(out:Path,seed:int=44,scenario:Path=YAML):
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(scenario,envs=1,device='cpu',seed=seed))
    first=snapshot(w)
    w.reset(done=np.array([1],np.uint8))
    second=snapshot(w)
    assert first['episode_id']+1==second['episode_id']
    assert first['building_footprints']!=second['building_footprints']
    assert first['blackout_regions']!=second['blackout_regions']
    assert first['target_cells']!=second['target_cells']
    assert first['uav_positions']!=second['uav_positions']
    assert first['gcs_position']==second['gcs_position']==[0.,0.,0.]
    fig,axs=plt.subplots(1,2,figsize=(16.6,9.0))
    fig.subplots_adjust(left=.06,right=.975,bottom=.20,top=.88,wspace=.16)
    flight_h=first['uav_positions'][0][2]
    roof_h=first['building_footprints'][0]['height_m']
    fig.suptitle(f'Real Warp resets | UAV altitude {flight_h:g} m | roof height {roof_h:g} m',fontsize=16,fontweight='bold')
    for ax,s in zip(axs,[first,second]):render_subplot(ax,s)
    legend=[
        Patch(facecolor='#F3A25F',edgecolor='#B75C1D',label='Obstacle: 15 rectangles (70–120 × 80–140 m)'),
        Patch(facecolor='#8EC8F0',edgecolor='#2379BD',label='No-network: 7 disjoint circles (100–140 m)'),
        Line2D([],[],marker='x',ls='none',color='#C02842',label='30 random targets ≥201m from GCS'),
        Line2D([],[],marker='^',ls='none',color='#119354',label='6 UAV launch within 150m of GCS'),
        Line2D([],[],marker='*',ls='none',color='#111827',label='GCS fixed at (0,0,0)'),
        Line2D([],[],ls=':',color='#A22444',label='GCS target exclusion R=201m'),
    ]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.022),ncols=3,fontsize=9,frameon=False,columnspacing=1.5)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=155,bbox_inches='tight',facecolor='white',pad_inches=.2)
    plt.close(fig)
    payload=dict(seed=seed,scenario=str(scenario.resolve().relative_to(ROOT) if scenario.resolve().is_relative_to(ROOT) else scenario.resolve()),
                 geometry='actual Warp CPU reset, no rendered model guesses',
                 episode_snapshots=[first,second])
    out.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    print(f'PNG={out}\nJSON={out.with_suffix(".json")}')
    for s in [first,second]:
        print(f"EP{s['episode_id']}: targets={len(s['target_cells'])}, buildings={len(s['building_footprints'])}, blackouts={len(s['blackout_regions'])}, "
              f"area_buildings={s['building_area_sum_m2']:.0f}m², estimated_blackout={s['blackout_area_fraction_estimate_pct']:.2f}%")
    return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=44)
    parser.add_argument('--scenario',type=Path,default=YAML)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    default_output = (ROOT/'docs/v242_evidence_driven_audit/real_warp_reset_v242_seed44.png'
                      if args.scenario.resolve() == YAML else Path(f"{args.scenario.stem}_seed{args.seed}.png"))
    run(args.output or default_output,args.seed,args.scenario)
