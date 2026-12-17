#!/usr/bin/env python3
"""Additional static symbol-binding guard; historical lock checkers stay immutable."""
import argparse
import ast
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.maintenance.verify_scenario_lock_v417 import safe_path,symbol_digest


def _module_bindings(node):
    """Find static bindings in module control flow, excluding local scopes.

    This rejects ordinary conditional replacement; it is not a sandbox or a
    general proof against dynamic mutation through globals()/exec()/imports.
    """
    if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
        yield node.name
        outer=list(node.decorator_list)
        if isinstance(node,ast.ClassDef):outer += list(node.bases)+list(node.keywords)
        else:outer += list(node.args.defaults)+[x for x in node.args.kw_defaults if x]
        for child in outer:yield from _module_bindings(child)
        return
    if isinstance(node,ast.Lambda):
        for child in [*node.args.defaults,*[x for x in node.args.kw_defaults if x]]:
            yield from _module_bindings(child)
        return
    if isinstance(node,ast.comprehension):
        for child in [node.iter,*node.ifs]:yield from _module_bindings(child)
        return
    if isinstance(node,ast.Name) and isinstance(node.ctx,(ast.Store,ast.Del)):
        yield node.id
    if isinstance(node,(ast.Import,ast.ImportFrom)):
        for alias in node.names:
            yield alias.asname or (alias.name.split('.')[0] if isinstance(node,ast.Import) else alias.name)
    if isinstance(node,(ast.ExceptHandler,ast.MatchAs,ast.MatchStar)) and node.name:
        yield node.name
    if isinstance(node,ast.MatchMapping) and node.rest:yield node.rest
    for child in ast.iter_child_nodes(node):yield from _module_bindings(child)


def checked_symbol_digest(path,name):
    digest=symbol_digest(path,name)
    tree=ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    if sum(binding==name for binding in _module_bindings(tree))!=1:
        raise ValueError(f'Multiple module bindings for locked symbol {name} in {path}')
    return digest


def check(root=ROOT):
    root=Path(root).resolve();errors=[]
    for version in (417,418,419,420):
        lock=root/f'research/zhang_xue/SCENARIO_LOCK_V{version}.json'
        for symbol in json.loads(lock.read_text()).get('symbols',[]):
            path=safe_path(root,symbol['path'])
            try:
                digest=checked_symbol_digest(path,symbol['name'])
                if digest!=symbol['sha256']:
                    raise ValueError('Locked symbol digest changed')
            except (ValueError,OSError,SyntaxError) as error:
                errors.append(f"V{version}: {symbol['path']}:{symbol['name']}: {error}")
    return sorted(set(errors))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',required=True)
    parser.add_argument('--root',type=Path,default=ROOT)
    errors=check(parser.parse_args().root)
    for error in errors:print('FAIL '+error)
    if not errors:print('PASS static module bindings of locked scenario symbols')
    return bool(errors)


if __name__=='__main__':raise SystemExit(main())
