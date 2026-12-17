"""Verify actual vendored UavNetSim bytes with or without Git metadata."""
import hashlib
import json
from pathlib import Path

PIN='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
MANIFEST=Path(__file__).resolve().parents[2]/'configs/provenance/uavnetsim_v1.json'
IGNORED={'.git','__pycache__','.pytest_cache','.ruff_cache'}

def verify_upstream_source(path):
    root=Path(path).resolve()
    data=json.loads(MANIFEST.read_text())
    if data.get('schema')!='V421_UPSTREAM_SOURCE_1' or data.get('commit')!=PIN or not data.get('files'):
        raise ValueError('UavNetSim pinned source manifest identity mismatch')
    for name,digest in data['files'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe upstream manifest path')
        file=root/relative
        if file.is_symlink() or not file.is_file():
            raise ValueError('UavNetSim missing/linked pinned file: '+name)
        if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError('UavNetSim source checksum mismatch: '+name)
    found={p.relative_to(root).as_posix() for p in root.rglob('*')
           if p.is_file() and not any(s in IGNORED for s in p.relative_to(root).parts)
           and p.suffix not in ('.pyc','.pyo')}
    extra=found-set(data['files'])
    if extra:raise ValueError('UavNetSim undeclared files: '+', '.join(sorted(extra)[:8]))
    return PIN
