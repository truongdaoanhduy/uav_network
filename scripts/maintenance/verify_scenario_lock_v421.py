"""Verify opt-in V421 closed-contact policy without re-sealing V420 ancestry."""
import argparse
import hashlib
import json
from pathlib import Path
try:
    from scripts.maintenance.verify_scenario_lock_v420 import check_lock as check_v420
    from scripts.maintenance.verify_scenario_lock_v417 import safe_path
except ModuleNotFoundError:
    from verify_scenario_lock_v420 import check_lock as check_v420
    from verify_scenario_lock_v417 import safe_path

ROOT=Path(__file__).resolve().parents[2]
PARENT='research/zhang_xue/SCENARIO_LOCK_V420.json'
PARENT_SHA256='739413e9e3241627389484a0faffb47937f550d15ad4356407d26ce4b83b22b1'
LOCK='research/zhang_xue/SCENARIO_LOCK_V421.json'


def check(root=ROOT):
    root=Path(root).resolve();data=json.loads((root/LOCK).read_text())
    errors=check_v420(root,root/PARENT)
    if data.get('schema')!='V421_CLOSED_CONTACT_LOCK_1':
        errors.append('V421 contact lock schema mismatch')
    if data.get('parent')!={'path':PARENT,'sha256':PARENT_SHA256}:
        errors.append('V421 parent identity changed')
    if hashlib.sha256((root/PARENT).read_bytes()).hexdigest()!=PARENT_SHA256:
        errors.append('V420 ancestry bytes changed')
    if data.get('contact_rule')!='v421_closed' or data.get('opt_in') is not True:
        errors.append('V421 scientific contact policy changed')
    for name,digest in data.get('files',{}).items():
        path=safe_path(root,name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            errors.append('V421 contact source changed: '+name)
    if not data.get('files'):errors.append('V421 contact inventory missing')
    return sorted(errors)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true',required=True)
    p.add_argument('--root',type=Path,default=ROOT);args=p.parse_args()
    errors=check(args.root)
    for error in errors:print('FAIL '+error)
    if not errors:print('PASS V421 closed-contact policy; V420 ancestry unchanged')
    return bool(errors)


if __name__=='__main__':raise SystemExit(main())
