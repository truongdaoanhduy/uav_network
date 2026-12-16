"""Read-only V420 scenario provenance; V419/V418/V417 remain immutable."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
try:
    from scripts.maintenance.verify_scenario_lock_v417 import safe_path,symbol_digest
except ModuleNotFoundError:
    from verify_scenario_lock_v417 import safe_path,symbol_digest

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_LOCK=Path('research/zhang_xue/SCENARIO_LOCK_V420.json')
ANCESTORS={
    'research/zhang_xue/SCENARIO_LOCK_V419.json':'e04c934addb5ee0b1bfed217981ebdae0a26cd0dfeff707dbe2144176365caff',
    'research/zhang_xue/SCENARIO_LOCK_V418.json':'27dd281aa2ea56ca1ef0df44500ff7ad69ff9f615f8fbe1ae83de9e768ff8b02',
    'research/zhang_xue/SCENARIO_LOCK_V417.json':'7050b283936442823ed3823c391ed5eb9d4a0da5319ed503d3823d6d06d2d377',
}


def check_lock(root:Path,manifest:Path)->list[str]:
    root=root.resolve();lock=json.loads(manifest.read_text());errors=[]
    if lock.get('schema')!='V420_SCENARIO_LOCK_V1':raise ValueError('Unsupported scenario lock schema')
    parent_path,parent_hash=next(iter(ANCESTORS.items()))
    if lock.get('parent')!={'path':parent_path,'sha256':parent_hash}:
        errors.append('unexpected V419 parent identity')
    ancestry={}
    for name,expected in ANCESTORS.items():
        path=safe_path(root,name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            errors.append('ancestor changed or missing: '+name)
        else:ancestry[name]=json.loads(path.read_text())
    if parent_path in ancestry:
        parent=ancestry[parent_path]
        if lock['profile']!=parent['profile']:errors.append('baseline scientific settings changed')
        if lock['frozen_prefixes']!=parent['frozen_prefixes']:errors.append('frozen prefixes changed')
        if lock['source_suffixes']!=parent['source_suffixes']:errors.append('source suffixes changed')
        if not set(parent['files']).issubset(lock['files']):errors.append('ancestor file inventory incomplete')
        expected={(s['path'],s['name']) for s in parent.get('symbols',[])}
        if {(s['path'],s['name']) for s in lock.get('symbols',[])}!=expected:
            errors.append('scientific symbol inventory changed')
    for name,expected in lock['files'].items():
        path=safe_path(root,name)
        if not path.is_file():errors.append('missing: '+name)
        elif hashlib.sha256(path.read_bytes()).hexdigest()!=expected:errors.append('changed: '+name)
    for prefix in lock['frozen_prefixes']:
        path=safe_path(root,prefix)
        if not path.is_dir():errors.append('missing directory: '+prefix)
        for file in path.rglob('*'):
            if file.is_file() and file.suffix in lock['source_suffixes']:
                name=file.relative_to(root).as_posix();safe_path(root,name)
                if name not in lock['files']:errors.append('unlocked new source: '+name)
    for symbol in lock.get('symbols',[]):
        try:actual=symbol_digest(safe_path(root,symbol['path']),symbol['name'])
        except (OSError,SyntaxError,ValueError) as error:
            errors.append('symbol missing/invalid: '+str(error))
        else:
            if actual!=symbol['sha256']:errors.append('symbol changed: '+symbol['path']+':'+symbol['name'])
    return sorted(errors)


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--manifest',type=Path,default=DEFAULT_LOCK)
    parser.add_argument('--check',action='store_true',help='Read-only; no reseal operation')
    args=parser.parse_args();path=args.manifest
    if not path.is_absolute():path=args.root/path
    try:errors=check_lock(args.root,path)
    except (OSError,ValueError,KeyError) as error:print('FAIL V420 lock: '+str(error));return 1
    if errors:print('\n'.join(['FAIL V420 lock',*errors]));return 1
    print('PASS V420 scenario; immutable V419/V418/V417 ancestry')
    return 0


if __name__=='__main__':raise SystemExit(main())
