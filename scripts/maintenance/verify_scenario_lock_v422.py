"""Verify the opt-in V422 no-route rule and immutable V421 parent."""
import argparse
import hashlib
import json
from pathlib import Path
try:
    from scripts.maintenance.verify_scenario_lock_v421 import check as check_v421
    from scripts.maintenance.verify_scenario_lock_v417 import safe_path
except ModuleNotFoundError:
    from verify_scenario_lock_v421 import check as check_v421
    from verify_scenario_lock_v417 import safe_path

ROOT=Path(__file__).resolve().parents[2]
PARENT='research/zhang_xue/SCENARIO_LOCK_V421.json'
PARENT_SHA256='576f6a0e210054a079644201415897c3f0f5a5c17e17af7e9c14e4a0fd340f02'
LOCK='configs/experiments/v422_no_route_lock.json'
FILES=('baselines_clean/study_protocol_v421.py','baselines_clean/events_v422.py','baselines_clean/network_step_v422.py',
    'baselines_clean/no_route_network_v422.py','baselines_clean/no_route_world_v422.py',
    'baselines_clean/no_route_config_v422.py',
    'scripts/experiments/v422_no_route_trials.py',
    'scripts/maintenance/verify_scenario_lock_v422.py','configs/experiments/v422_no_route.yaml')


def check(root=ROOT):
    root=Path(root).resolve()
    errors=list(check_v421(root))
    data=json.loads((root/LOCK).read_text())
    if data.get('schema')!='V422_NO_ROUTE_BACKOFF_LOCK_1' or data.get('opt_in') is not True:
        errors.append('V422 lock schema/opt-in mismatch')
    if data.get('parent')!={'path':PARENT,'sha256':PARENT_SHA256}:
        errors.append('V422 parent identity changed')
    if hashlib.sha256((root/PARENT).read_bytes()).hexdigest()!=PARENT_SHA256:
        errors.append('V421 parent bytes changed')
    if data.get('network_rule')!='v422_no_route' or data.get('no_route_is_busy') is not False:
        errors.append('V422 network policy changed')
    files=data.get('files',{})
    if set(files)!=set(FILES):errors.append('V422 source inventory changed')
    for name,digest in files.items():
        path=safe_path(root,name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            errors.append('V422 source changed: '+name)
    return sorted(errors)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',required=True,action='store_true')
    p.add_argument('--root',type=Path,default=ROOT)
    args=p.parse_args();errors=check(args.root)
    for error in errors:print('FAIL '+error)
    if not errors:print('PASS V422 no-route policy; V421/V420 ancestry unchanged')
    return bool(errors)


if __name__=='__main__':raise SystemExit(main())
