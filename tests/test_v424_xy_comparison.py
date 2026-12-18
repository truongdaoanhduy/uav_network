import json


def test_paired_study_matches_initialization_and_selects_before_heldout(tmp_path):
    from scripts.experiments.v424_xy_compare import main
    main(['--output', str(tmp_path/'study'), '--profile', 'smoke', '--device', 'cpu',
          '--outer-steps', '8'])
    report = json.loads((tmp_path/'study/comparison.json').read_text())
    assert len(report['validation']) == 2
    assert report['validation'][0]['case_map_sha256'] == report['validation'][1]['case_map_sha256']
    assert len(report['heldout']) == 1
    assert report['selection_used_heldout'] is False
