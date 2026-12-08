#!/usr/bin/env python3
"""Read-only SHA256 verification of already-closed incremental UAV audit gates.

Never auto-update hashes. Reopening a gate is a deliberate new change that must
be audited/tested and documented before replacing its recorded fingerprints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'docs/V349_INCREMENTAL_AUDIT/gates.json'


def verify(manifest: Path, gate_id: str | None = None) -> tuple[bool, list[str]]:
    data = json.loads(manifest.read_text(encoding='utf-8'))
    lines = []
    selected = [g for g in data['gates'] if gate_id is None or g['id'] == gate_id]
    if not selected:
        return False, [f'UNKNOWN_GATE {gate_id}']
    valid = True
    for gate in selected:
        ident, status = gate['id'], gate['status']
        if status == 'PENDING':
            lines.append(f'{ident} PENDING (not checked or locked)')
            continue
        if status != 'LOCKED_CPU':
            valid = False
            lines.append(f'{ident} NOT_LOCKED status={status}')
            continue
        for filename, expected in gate.get('locked_sha256', {}).items():
            path = (ROOT / filename).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                valid = False
                lines.append(f'{ident} LOCK_VIOLATION missing/unsafe file: {filename}')
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                valid = False
                lines.append(f'{ident} LOCK_VIOLATION {filename} expected={expected} actual={actual}')
            else:
                lines.append(f'{ident} VERIFIED {filename}')
        if not gate.get('locked_sha256'):
            valid = False
            lines.append(f'{ident} LOCK_VIOLATION empty file list')
    return valid, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate', help='Verify one gate, or all locked gates if omitted')
    parser.add_argument('--manifest', type=Path, default=DEFAULT, help='Override only for testing')
    args = parser.parse_args()
    success, lines = verify(args.manifest, args.gate)
    print('\n'.join(lines))
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
