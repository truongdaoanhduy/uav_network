"""V270 data verification: do not mistake an incomplete paired run for evidence."""
import json
import pytest
from scripts.audits.v270_phy_ablation_summary import MODELS, MODES, summarize


def _make_sample_files(root, seed=44):
    for mode,steps in MODES.items():
        for i,model in enumerate(MODELS):
            obj={'seed':seed,'envs':16,'steps':steps,'planned_targets':640,'planning_failures':0,
                 'return_home':mode=='return_home',
                 'missed_targets_by_world':[[] for _ in range(16)],
                 'progress':[{'tick':tick,'failed':0,'geometry':0,'overflow':0,
                              'mean_target_cells_sensed':40.,
                              'mean_gcs_confirmed':40. if mode=='return_home' else float(20+i),
                              'all40_gcs_worlds':16 if mode=='return_home' else 0,
                              'target_route_done_agents':96,'route_done_agents':96}
                              for tick in ([600] if steps==600 else [600,1200])]}
            (root/f'{model}_{mode}_s{seed}_16x{steps}.json').write_text(json.dumps(obj))


def test_reads_all_three_phy_profiles_and_two_delivery_modes(tmp_path):
    _make_sample_files(tmp_path)
    x=summarize(tmp_path,(44,))
    assert len(x['aggregate'])==6 and len(x['entries'])==6
    assert next(r['mean_gcs_confirmed'] for r in x['aggregate'] if r['model']=='binary_nlos' and r['mode']=='no_return')==20.
    assert all(r['mean_gcs_confirmed']==40. for r in x['aggregate'] if r['mode']=='return_home')


def test_refuses_wrong_scene_and_training_counts(tmp_path):
    _make_sample_files(tmp_path)
    p=tmp_path/'multi_obstacle_no_return_s44_16x1200.json'
    d=json.loads(p.read_text()); d['planned_targets']=639
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Inconsistent oracle planning count'):
        summarize(tmp_path,(44,))


def test_rejects_unpaired_sensor_miss_sets(tmp_path):
    _make_sample_files(tmp_path)
    p=tmp_path/'rooftop_knife_edge_return_home_s44_16x600.json'
    d=json.loads(p.read_text());d['missed_targets_by_world'][0]=[89]
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Unobserved target sets differ'):
        summarize(tmp_path,(44,))


def test_rejects_unfinished_runs_and_physics_failures(tmp_path):
    _make_sample_files(tmp_path)
    p=tmp_path/'rooftop_knife_edge_no_return_s44_16x1200.json'
    d=json.loads(p.read_text());d['progress'][-1]['tick']=450
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Incomplete run'):
        summarize(tmp_path,(44,))
    d['progress'][-1]['tick']=1200;d['progress'][-1]['overflow']=1
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Safety/network error'):
        summarize(tmp_path,(44,))
