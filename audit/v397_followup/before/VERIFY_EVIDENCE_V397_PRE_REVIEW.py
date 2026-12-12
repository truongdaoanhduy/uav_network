"""Verify bundled experiment provenance and local report links without training."""
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HASH_FIELDS = ('dataset_sha256', 'matd3_sha256', 'probe_sha256', 'runner_sha256',
    'base_matd3_sha256', 'batch_norm_wrapper_sha256', 'batch_norm_trial_sha256',
    'causal_probe_sha256', 'safe_tanh_reference_sha256', 'cpu_target_guard_sha256')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    by_hash = {}
    for path in ROOT.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.npz') and '__pycache__' not in path.parts:
            by_hash.setdefault(sha(path), []).append(path.relative_to(ROOT).as_posix())
    rows = json.loads((HERE / 'EXPERIMENTS_V397.json').read_text())
    matches = []
    for row in rows:
        path = HERE / row['evidence']
        assert sha(path) == row['sha256'], path
        assert path.with_suffix('.log').is_file(), path
        data = json.loads(path.read_text())
        assert data['strict_fp32'] and not data['convergence_proven'], path
        assert all(point['finite'] for point in data['trajectory']), path
        assert row['final_saturation_pct'] == data['trajectory'][-1]['tanh099_pct_active'], path
        for key in HASH_FIELDS:
            if data.get(key):
                locations = by_hash.get(data[key], [])
                assert locations, (row['case'], key, data[key])
                matches.append({'case': row['case'], 'field': key, 'sha256': data[key],
                                'matching_bundled_files': locations})
    historical = json.loads((HERE / 'HISTORICAL_EVIDENCE_AVAILABILITY_V397.json').read_text())
    assert not historical['missing']
    for item in historical['files']:
        assert sha(ROOT / item['path']) == item['sha256'], item
    local_links = []
    docs = [ROOT / 'START_HERE_V397_ROOT_CAUSE_VI.md',
            ROOT / 'docs/v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md',
            ROOT / 'docs/v397_root_cause/GPU_WORLD_STATUS_V397.md']
    for doc in docs:
        assert doc.is_file(), doc
        for target in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
            if target.startswith(('http:', 'https:', '#')):
                continue
            resolved = (doc.parent / target.split('#', 1)[0]).resolve()
            assert resolved.is_relative_to(ROOT.resolve()) and resolved.is_file(), (doc, target)
            local_links.append({'document': doc.relative_to(ROOT).as_posix(), 'target': target})
    report = {'schema': 'V397_BUNDLED_EVIDENCE_VERIFICATION', 'passed': True,
        'learner_experiments': len(rows), 'individual_hash_references_checked': len(matches),
        'unique_referenced_hashes': len({m['sha256'] for m in matches}),
        'historical_evidence_files_checked': len(historical['files']),
        'local_links_checked': len(local_links), 'hash_matches': matches,
        'local_links': local_links,
        'limits': ['Verifies provenance and consistency, not scientific correctness of every legacy claim.',
                   'Repeated references are not unique source files or independent experimental seeds.']}
    (HERE / 'BUNDLED_EVIDENCE_VERIFICATION_V397.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('hash_matches', 'local_links')}))


if __name__ == '__main__':
    main()
