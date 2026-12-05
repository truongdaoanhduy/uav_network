import json
import pytest
from scripts.audits.v271_sinr_summary import summarize
from scripts.audits.v271_sinr_shadow_multipath_gpu import MODES


def populate(d):
    for route in ('no_return','return_home'):
        for mode in MODES:
            record={'seed':44,'envs':16,'steps':600,'return_home':route=='return_home',
                'planned_targets':640,'planning_failures':0,
                'missed_targets_by_world':[[] for _ in range(16)],
                'progress':[dict(tick=t,mean_target_cells_sensed=40.,
                    mean_gcs_confirmed=40. if route=='return_home' else 20.,
                    all40_gcs_worlds=16 if route=='return_home' else 0,
                    mean_gcs_evidence_seen=30.,mean_uav_distance_from_gcs_m=250.,
                    failed=0,geometry=0,overflow=0) for t in (150,300,450,600)]}
            (d/f'{mode}_{route}_s44_e16_t600.json').write_text(json.dumps(record))


def test_paired_summary_reads_all_variants(tmp_path):
    populate(tmp_path)
    x=summarize(tmp_path,(44,))
    assert len(x['rows'])==8
    assert len(x['aggregate'])==8
    assert sum(r['full40_maps'] for r in x['aggregate'] if r['route']=='return_home')==64


def test_rejects_mismatch_and_failures(tmp_path):
    populate(tmp_path)
    p=tmp_path/'full_return_home_s44_e16_t600.json';a=json.loads(p.read_text())
    a['missed_targets_by_world'][2]=[99]
    p.write_text(json.dumps(a))
    with pytest.raises(ValueError,match='Non-paired'):
        summarize(tmp_path,(44,))
    a['missed_targets_by_world'][2]=[];a['progress'][0]['overflow']=1
    p.write_text(json.dumps(a))
    with pytest.raises(ValueError,match='rejected'):
        summarize(tmp_path,(44,))
