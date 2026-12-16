#!/usr/bin/env python3
"""Collect the entire current repository, run every file, and preserve all failures."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def run(output: Path, files_per_group: int) -> int:
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join((str(ROOT), str(ROOT/'research/zhang_xue/src'),
        str(ROOT/'baselines/matd3_masac/src'), str(ROOT/'third_party/UavNetSim'),
        env.get('PYTHONPATH', '')))
    collect = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q'],
        cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output/'COLLECT.log').write_text(collect.stdout)
    if collect.returncode:
        print(collect.stdout, flush=True)
        return collect.returncode
    nodes = [line.strip() for line in collect.stdout.splitlines()
             if re.match(r'^[\w./-]+\.py::', line)]
    count = re.search(r'(\d+) tests? collected', collect.stdout)
    if not count or len(nodes) != int(count[1]) or len(nodes) != len(set(nodes)):
        raise RuntimeError('Collection inventory is incomplete or duplicated')
    files = sorted({node.split('::')[0] for node in nodes})
    isolated = {'tests/test_v414_cuda_allocator_reclaim.py',
        'tests/test_v414_cuda_scale.py', 'tests/test_v415_baseline_scale.py',
        'tests/test_v420_cuda_resume_allocator.py'}
    regular = [name for name in files if name not in isolated]
    groups = [regular[i:i+files_per_group] for i in range(0,len(regular),files_per_group)]
    groups += [[name] for name in sorted(isolated.intersection(files))]
    assert Counter(name for group in groups for name in group) == Counter(files)
    combined = ET.Element('testsuites')
    records = []
    exit_code = 0
    for index, group in enumerate(groups):
        report = output/f'part_{index:03}.xml'
        log = output/f'part_{index:03}.log'
        with log.open('w') as stream:
            result = subprocess.run([sys.executable, '-m', 'pytest', '-q', *group,
                f'--junitxml={report}'], cwd=ROOT, env=env, stdout=stream,
                stderr=subprocess.STDOUT)
        if result.returncode not in (0,1) or not report.is_file():
            raise RuntimeError(f'Group {index} aborted: exit={result.returncode}; see {log}')
        for suite in ET.parse(report).getroot().iter('testsuite'):
            combined.append(suite)
        records.append({'index':index, 'files':group, 'exit_code':result.returncode})
        exit_code = exit_code or result.returncode
        print(f'Completed group {index+1}/{len(groups)}: exit={result.returncode}',flush=True)
    totals = {key:sum(int(s.get(key,0)) for s in combined)
              for key in ('tests','failures','errors','skipped')}
    summary = {**totals, 'collected_nodes':len(nodes),'test_files':len(files),
        'all_groups_executed':len(records)==len(groups),'groups':records,
        'exit_code':exit_code,
        'note':'JUnit may include pytest runtime subtests; collected_nodes is the collection count.'}
    ET.ElementTree(combined).write(output/'FULL.xml',encoding='utf-8',xml_declaration=True)
    (output/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'}),flush=True)
    return exit_code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--files-per-group',type=int,default=20)
    args = parser.parse_args()
    if args.files_per_group < 1:
        parser.error('--files-per-group must be positive')
    raise SystemExit(run(args.output.resolve(),args.files_per_group))
