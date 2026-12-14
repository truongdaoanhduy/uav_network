#!/usr/bin/env python3
"""Run the explicit supported-baseline regression inventory, without hiding history."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--junitxml', type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT/'tests/active_baseline_v415.json').read_text())
    paths = manifest['test_paths'] + manifest.get('retained_nodeids_v417', [])
    for name in paths:
        path = Path(name.split("::")[0])
        if path.is_absolute() or '..' in path.parts or not (ROOT/path).is_file():
            raise ValueError(f'Invalid or missing regression path: {name}')
    print(f'V417 supported regression inventory: {len(paths)} file/node selectors', flush=True)
    # These tests intentionally allocate most of a 12GB GPU. Give them fresh
    # processes after the general suite exits, without excluding any test.
    isolated = ['tests/test_v414_cuda_allocator_reclaim.py',
        'tests/test_v414_cuda_scale.py', 'tests/test_v415_baseline_scale.py']
    assert all(p in paths for p in isolated)
    groups = [[p for p in paths if p not in isolated]] + [[p] for p in isolated]
    assert sorted(p for group in groups for p in group) == sorted(paths)
    combined = ET.Element('testsuites')
    exit_code = 0
    with tempfile.TemporaryDirectory(prefix='uav_v415_pytest_') as work:
        for index, group in enumerate(groups):
            report = Path(work)/f'part_{index}.xml'
            print(f'V417 group {index+1}/{len(groups)}: {len(group)} files', flush=True)
            command = [sys.executable, '-m', 'pytest', '-q', *group,
                f'--junitxml={report}']
            result = subprocess.run(command, cwd=ROOT)
            exit_code = exit_code or result.returncode
            if not report.is_file():
                raise RuntimeError(f'Pytest produced no report for group {index}')
            suites = ET.parse(report).getroot()
            for suite in suites.iter('testsuite'):
                combined.append(suite)
    totals = {key:sum(float(s.get(key,0)) for s in combined)
        for key in ('tests','failures','errors','skipped','time')}
    print('V417 aggregate JUnit:', json.dumps(totals), flush=True)
    if args.junitxml is not None:
        args.junitxml.parent.mkdir(parents=True,exist_ok=True)
        ET.ElementTree(combined).write(args.junitxml,encoding='utf-8',xml_declaration=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
