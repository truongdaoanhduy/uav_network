"""Build exact V396-to-V397 code review material from the immutable source ZIP."""
from pathlib import Path
import argparse
import ast
import difflib
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED_BASE = 'b8ba5ca4cde72266b2cf962f21761c237b628f94c5a0277cf7e9191b68ac0d40'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    assert digest(args.baseline.read_bytes()) == EXPECTED_BASE
    with zipfile.ZipFile(args.baseline) as archive:
        old = {item.filename: archive.read(item) for item in archive.infolist()
               if not item.is_dir()}
    missing = [name for name in old if not (ROOT / name).is_file()]
    assert not missing, missing
    changed = [name for name, data in old.items() if (ROOT / name).read_bytes() != data]
    code_existing = sorted(name for name in changed if Path(name).suffix in ('.py', '.toml'))
    new_code = []
    for path in ROOT.rglob('*.py'):
        name = path.relative_to(ROOT).as_posix()
        if name in old or any(part in path.parts for part in ('__pycache__', 'before', 'research_sources')):
            continue
        new_code.append(name)
    new_code.sort()
    chunks = []
    entries = []
    for name in code_existing + new_code:
        before = old.get(name, b'')
        after = (ROOT / name).read_bytes()
        if Path(name).suffix == '.py':
            ast.parse(after.decode('utf-8'), filename=name)
        chunks.extend(difflib.unified_diff(before.decode('utf-8').splitlines(keepends=True),
            after.decode('utf-8').splitlines(keepends=True),
            fromfile='a/' + name if name in old else '/dev/null', tofile='b/' + name))
        entries.append({'path': name, 'kind': 'modified' if name in old else 'new',
                        'before_sha256': digest(before) if name in old else None,
                        'after_sha256': digest(after), 'after_bytes': len(after)})
    patch = HERE / 'SOURCE_CHANGES_V397.patch'
    patch.write_text(''.join(chunks))
    report = {
        'schema': 'V397_SOURCE_DELTA_AGAINST_IMMUTABLE_V396',
        'baseline_zip_sha256': EXPECTED_BASE,
        'original_files': len(old), 'missing_original_paths': missing,
        'code_files': entries, 'code_patch': patch.relative_to(ROOT).as_posix(),
        'code_patch_sha256': digest(patch.read_bytes()),
        'scope': 'Existing changed Python/TOML and new V397 Python, excluding before/ and licensed research-source snapshots.',
        'all_existing_content_changes_at_generation': sorted(changed),
        'new_noncode_artifacts': 'Full ZIP and external contents manifest include evidence, fixtures, reports and plots.',
        'syntax_parse': 'passed for each Python file in code_files',
        'note': 'Packaging manifest refreshes happen after independent review. This is a code delta, not a claim every legacy file was scientifically audited.'}
    (HERE / 'SOURCE_CHANGES_V397.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'modified_code': len(code_existing), 'new_code': len(new_code),
                      'patch_bytes': patch.stat().st_size, 'original_paths_retained': len(old)}))


if __name__ == '__main__':
    main()
