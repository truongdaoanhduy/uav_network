"""Execute retained baseline selectors plus V418/V419/V420 checks; isolate allocations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join((str(ROOT),str(ROOT/'research/zhang_xue/src'),
        str(ROOT/'baselines/matd3_masac/src'),str(ROOT/'third_party/UavNetSim'),
        env.get('PYTHONPATH','')))
    j=json.loads((ROOT/'tests/active_baseline_v415.json').read_text())
    paths=j['test_paths']+j.get('retained_nodeids_v417',[])
    paths+=sorted(str(p.relative_to(ROOT)) for p in list((ROOT/'tests').glob('test_v418*.py'))+list((ROOT/'tests').glob('test_v419*.py'))+list((ROOT/'tests').glob('test_v420*.py')))
    paths=list(dict.fromkeys(paths))
    isolated=['tests/test_v414_cuda_allocator_reclaim.py',
              'tests/test_v414_cuda_scale.py','tests/test_v415_baseline_scale.py',
              'tests/test_v420_cuda_resume_allocator.py']
    assert all(n in paths for n in isolated)
    groups=[[n for n in paths if n not in isolated]]+[[n] for n in isolated]
    combined=ET.Element('testsuites');records=[]
    for i,g in enumerate(groups):
        for n in g:
            part=Path(n.split('::')[0])
            assert not part.is_absolute() and '..' not in part.parts and (ROOT/part).is_file()
        report=out/f'part_{i}.xml'
        with (out/f'part_{i}.log').open('w') as f:
            r=subprocess.run([sys.executable,'-m','pytest','-q',*g,f'--junitxml={report}'],
                             cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if not report.is_file():raise RuntimeError(f'No report: group {i}; exit {r.returncode}')
        for s in ET.parse(report).getroot().iter('testsuite'):combined.append(s)
        records.append({'group':i,'selectors':g,'exit_code':r.returncode})
        print(f'Group {i+1}/{len(groups)}: exit={r.returncode}',flush=True)
    totals={k:sum(int(s.get(k,0)) for s in combined) for k in ['tests','failures','errors','skipped']}
    code=next((r['exit_code'] for r in records if r['exit_code']),0)
    summary={**totals,'exit_code':code,'groups':records,'selectors':len(paths)}
    ET.ElementTree(combined).write(out/'FULL.xml',encoding='utf-8',xml_declaration=True)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'}),flush=True)
    return code

if __name__=='__main__':raise SystemExit(main())
