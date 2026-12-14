#!/usr/bin/env python3
"""Read-only V417 scenario fingerprint check. Learner internals are outside the lock."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = Path('research/zhang_xue/SCENARIO_LOCK_V417.json')


def safe_path(root: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or not name or '\\' in name:
        raise ValueError(f'Unsafe lock path: {name}')
    result = (root/path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f'Unsafe lock path: {name}')
    return result


def symbol_digest(path: Path, name: str) -> str:
    """Hash one top-level definition, including decorators, without locking its peers."""
    source = path.read_text(encoding='utf-8-sig')
    lines = source.splitlines(keepends=True)
    matches = []
    for node in ast.parse(source).body:
        names = [getattr(node,'name',None)]
        if isinstance(node,(ast.Assign,ast.AnnAssign)):
            targets = node.targets if isinstance(node,ast.Assign) else [node.target]
            names += [target.id for target in targets if isinstance(target,ast.Name)]
        if name in names:
            matches.append(node)
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one top-level symbol {name} in {path}')
    node = matches[0]
    start = min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
    return hashlib.sha256(''.join(lines[start-1:node.end_lineno]).encode()).hexdigest()


def check_lock(root: Path, manifest: Path) -> list[str]:
    root = root.resolve()
    lock = json.loads(manifest.read_text())
    if lock.get('schema') != 'V417_SCENARIO_LOCK_V1':
        raise ValueError('Unsupported scenario lock schema')
    errors = []
    files = lock['files']
    for name, expected in files.items():
        path = safe_path(root,name)
        if not path.is_file():
            errors.append(f'missing: {name}')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f'changed: {name}')
    for prefix in lock['frozen_prefixes']:
        folder = safe_path(root,prefix)
        if not folder.is_dir():
            errors.append(f'missing directory: {prefix}')
            continue
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in lock['source_suffixes']:
                name = path.relative_to(root).as_posix()
                safe_path(root,name)
                if name not in files:
                    errors.append(f'unlocked new source: {name}')
    for symbol in lock.get('symbols',[]):
        path = safe_path(root,symbol['path'])
        try:
            digest = symbol_digest(path,symbol['name'])
        except (OSError,SyntaxError,ValueError) as exc:
            errors.append(f'symbol missing/invalid: {symbol["path"]}:{symbol["name"]}: {exc}')
        else:
            if digest != symbol['sha256']:
                errors.append(f'symbol changed: {symbol["path"]}:{symbol["name"]}')
    return sorted(errors)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--manifest',type=Path,default=DEFAULT_LOCK)
    parser.add_argument('--check',action='store_true',help='Read-only verification (the default)')
    args = parser.parse_args()
    manifest = args.manifest if args.manifest.is_absolute() else args.root/args.manifest
    try:
        errors = check_lock(args.root,manifest)
    except (OSError,ValueError,KeyError) as exc:
        print(f'FAIL scenario lock: {exc}')
        return 1
    if errors:
        print('\n'.join(['FAIL scenario lock',*errors]))
        return 1
    lock = json.loads(manifest.read_text())
    print(f'PASS V417 scenario lock: {len(lock["files"])} files, {len(lock.get("symbols",[]))} symbols')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
