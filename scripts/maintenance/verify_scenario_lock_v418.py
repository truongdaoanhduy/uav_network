"""Read-only V418 scenario provenance with the immutable V417 parent."""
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
DEFAULT_LOCK=Path("research/zhang_xue/SCENARIO_LOCK_V418.json")
PARENT_SHA256="7050b283936442823ed3823c391ed5eb9d4a0da5319ed503d3823d6d06d2d377"

def check_lock(root:Path,manifest:Path)->list[str]:
    root=root.resolve()
    lock=json.loads(manifest.read_text())
    if lock.get("schema")!="V418_SCENARIO_LOCK_V1":
        raise ValueError("Unsupported scenario lock schema")
    errors=[]
    parent=lock["parent"]
    if parent["sha256"]!=PARENT_SHA256:
        errors.append("unexpected V417 parent identity")
    parent_path=safe_path(root,parent["path"])
    if not parent_path.is_file() or hashlib.sha256(parent_path.read_bytes()).hexdigest()!=PARENT_SHA256:
        errors.append("V417 parent changed or missing")
    for name,expected in lock["files"].items():
        p=safe_path(root,name)
        if not p.is_file():errors.append(f"missing: {name}")
        elif hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            errors.append(f"changed: {name}")
    for prefix in lock["frozen_prefixes"]:
        p=safe_path(root,prefix)
        if not p.is_dir():errors.append(f"missing directory: {prefix}")
        for f in p.rglob("*"):
            if f.is_file() and f.suffix in lock["source_suffixes"]:
                name=f.relative_to(root).as_posix()
                safe_path(root,name)
                if name not in lock["files"]:errors.append(f"unlocked new source: {name}")
    for s in lock.get("symbols",[]):
        try:actual=symbol_digest(safe_path(root,s["path"]),s["name"])
        except (OSError,SyntaxError,ValueError) as e:
            errors.append(f"symbol missing/invalid: {s['path']}:{s['name']}: {e}")
        else:
            if actual!=s["sha256"]:errors.append(f"symbol changed: {s['path']}:{s['name']}")
    return sorted(errors)

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--manifest",type=Path,default=DEFAULT_LOCK)
    p.add_argument("--check",action="store_true",help="Read-only verification; no reseal operation")
    a=p.parse_args()
    path=a.manifest if a.manifest.is_absolute() else a.root/a.manifest
    try:errors=check_lock(a.root,path)
    except (OSError,ValueError,KeyError) as e:
        print(f"FAIL V418 lock: {e}");return 1
    if errors:print("\n".join(["FAIL V418 lock",*errors]));return 1
    lock=json.loads(path.read_text())
    print(f"PASS V418 scenario: {len(lock['files'])} files; immutable V417 parent")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
