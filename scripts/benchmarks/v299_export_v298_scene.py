#!/usr/bin/env python3
"""Capture one REAL V298 GPU-reset scenario and create UavNetSim SceneModel JSON.

Run with the project's existing GPU/Warp interpreter. To construct an RT scene,
use original UavNetSim's main.py compile-scene --no-osm2world separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/zhang_xue/src'))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=44)
    args = ap.parse_args()
    if args.seed != 44:
        raise ValueError("V299 scene artifact filenames are pinned to seed 44")
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288

    yaml_path = ROOT / 'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml'
    p = GPUWorldV80Params.from_yaml(
        yaml_path,
        envs=1, device=args.device, seed=args.seed,
        cw_inclusive_upper=0, enable_strongest_capture=True,
        zhang_force_action=True, zhang_reward_no_shield=True,
        scenario_overrides=(
            'w_loc_team=0.0', 'exploration_reward_mode=ds_ignorance',
            'enable_peer_dissemination=true', 'enable_data_mule_forwarding=true',
        ),
    )
    world = WarpParallelMissionV288(p)
    buildings = world.build_wp.numpy().tolist()
    positions = world.buffers['positions'].numpy()[0].tolist()
    blackouts = world.blackout_wp.numpy().tolist()
    assert len(buildings) == 10 and len(positions) == 7 and len(blackouts) == 3
    features = []
    for i, (cx, cy, half_w, neg_half_l, height) in enumerate(buildings):
        assert half_w > 0 and neg_half_l < 0 and height > 0
        half_l = -neg_half_l
        features.append({
            'id': f'v298-bldg-{i}', 'category': 'building',
            'height': height, 'material': 'itu_concrete',
            'source': 'V298 GPU random reset seed='+str(args.seed),
            'footprint': [
                {'x': cx - half_w, 'y': cy - half_l},
                {'x': cx + half_w, 'y': cy - half_l},
                {'x': cx + half_w, 'y': cy + half_l},
                {'x': cx - half_w, 'y': cy + half_l},
            ],
        })
    scene = {
        'schema_version': 1, 'name': 'V298 10 buildings seed '+str(args.seed),
        'anchor': {'latitude': 0., 'longitude': 0.},
        'size_x': 1000., 'size_y': 1000.,
        'features': features,
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out/'scene_v298_seed44.json').write_text(json.dumps(scene, indent=2)+'\n')
    (out/'geometry_v298_seed44.json').write_text(json.dumps({
        'seed': args.seed, 'description': 'Actual V298 reset; six UAV + GCS',
        'positions': positions, 'buildings': buildings, 'blackouts': blackouts,
    }, indent=2)+'\n')
    print('scene_exported', out, 'buildings', len(buildings), 'radios', len(positions))


if __name__ == '__main__':
    main()
