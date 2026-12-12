"""Validate saved V268 raw GPU evidence from a Git-ignored outputs directory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def verify(directory:Path):
    def load(name):
        data=json.loads((directory/name).read_text())
        assert data['envs']==16 and data['seed']==44 and data['planned_targets']==640
        assert data['progress'] and data['progress'][-1]['tick'] in (600,1200)
        return data
    stationary=load('v268_oracle_routes_16x1200.json')
    returning=load('v268_oracle_return_16x1200.json')
    diagnostic=load('v268_oracle_return_diag_16x600.json')
    no=stationary['progress'][-1]
    yes=returning['progress'][-1]
    assert no['tick']==yes['tick']==1200
    assert no['mean_target_cells_sensed']==yes['mean_target_cells_sensed']==39.875
    assert no['mean_gcs_confirmed']==26.0
    assert yes['mean_gcs_confirmed']==39.875
    assert yes['all40_gcs_worlds']==14
    assert all(not row['failed'] and not row['geometry'] and not row['overflow'] for item in (stationary,returning) for row in item['progress'])
    assert diagnostic['missed_targets_by_world'][10]==[167]
    assert diagnostic['missed_targets_by_world'][12]==[111]
    assert sum(map(len,diagnostic['missed_targets_by_world']))==2
    assert len(diagnostic['unfinished_target_routes'])==6
    print('V268_SAVED_EVIDENCE_PASS')
    print('sensed_per_map',yes['mean_target_cells_sensed'])
    print('gcs_confirmed_no_return',no['mean_gcs_confirmed'])
    print('gcs_confirmed_with_return',yes['mean_gcs_confirmed'])
    print('worlds_40of40_gcs_with_return',yes['all40_gcs_worlds'])
    print('unobserved_map_cell',[(10,167),(12,111)])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--evidence-dir',type=Path,default=Path('outputs/v268_reachability_evidence'))
    a=ap.parse_args()
    verify(a.evidence_dir)
