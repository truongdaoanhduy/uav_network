from zhang_xue.configuration.loader import load_scenario
from scripts.maintenance.scenario_conflict_audit import analyze
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
S=BASE/'research/zhang_xue/configs/scenario_v67_datamule_1km.yaml'




def test_audit_default_queue_mismatch_explicit():
    report=analyze(load_scenario(S))
    q=next(x for x in report['findings'] if x['id']=='NET-01')
    assert 'queue=64' in q['finding']
    assert '--warp-q-cap 64' in q['recommended_action']
