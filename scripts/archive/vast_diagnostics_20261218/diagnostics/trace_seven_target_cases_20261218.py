"""Trace every retained target-count discrepancy without choosing a numerical reference."""
from pathlib import Path
import hashlib,json,os,subprocess
BASE=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
out=BASE/'test1000-seven-target-cases-20261218'
out.mkdir(exist_ok=False)
source=json.loads((BASE/'legacy-vs-v2-full-schema-20261218/SUMMARY.json').read_text())
cases=[r['case_id'] for r in source['target_differences']]
assert len(cases)==7
trace=BASE/'trace_test1000_target_case_20261218.py'
protocol=dict(case_ids=cases,purpose='Causal diagnostics only; no policy/reference selection using Test',
    source_summary_sha256=hashlib.sha256((BASE/'legacy-vs-v2-full-schema-20261218/SUMMARY.json').read_bytes()).hexdigest(),
    trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),reference_choice='PENDING_OWNER')
(out/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
rows=[]
for case in cases:
    with (out/f'case_{case:04d}.log').open('x') as log:
        code=subprocess.run(['/root/uav-v421-venv/bin/python',str(trace),str(case)],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    if code:
        (out/'STATUS.json').write_text(json.dumps(dict(status='FAILED',case_id=case,exit_code=code)))
        raise RuntimeError('Controlled trace failed; inspect retained per-case log')
    data=json.loads((out/f'case_{case:04d}'/'SUMMARY.json').read_text())
    row={k:v for k,v in data.items() if k!='rows'}
    rows.append(row)
    (out/'PROGRESS.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(row),flush=True)
summary=dict(status='COMPLETE',scope='All7 target-count differences, controlled E1 traces; not all55 non-energy cases or general cross-hardware proof',
    cases=rows,reproduced_target_pairs=sum(r['reproduces_both_test_target_counts'] for r in rows),
    same_initial_observations=all(r['initial_observations_equal'] for r in rows),
    reference_choice='PENDING_OWNER')
(out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
