"""Sequential recheck of the exact failures from the complete CPU inventory.

Keeps historical frozen-source/CUDA/external-evidence failures visible. Does
not change pytest marks, expected hashes, or production scientific settings.
"""
from pathlib import Path
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=Path(__file__).resolve().parent/'evidence'


def main():
    tree=ET.parse(EVIDENCE/'FULL_CPU_INVENTORY.xml')
    selected=[]
    rename={'test_real_v362_rollout_production_sum_parity_and_max_diff_without_source_changes':
            'test_current_rollout_production_sum_parity_and_max_diff_without_source_changes'}
    mappings=[]
    for case in tree.iter('testcase'):
        if case.find('failure') is None and case.find('error') is None:
            continue
        parts=case.attrib['classname'].split('.')
        for cut in range(len(parts),0,-1):
            path=Path(*parts[:cut]).with_suffix('.py')
            if (ROOT/path).is_file():break
        else:raise RuntimeError(f'Cannot resolve {case.attrib}')
        old=case.attrib['name'];name=rename.get(old,old)
        node='::'.join([path.as_posix(),*parts[cut:],name])
        selected.append(node)
        if old!=name:mappings.append({'old':old,'current':name})
    command=[sys.executable,'-m','pytest','-q','--tb=line',*selected,
             f'--junitxml={EVIDENCE / "CPU_INITIAL_FAILURES_RECHECK.xml"}']
    log=EVIDENCE/'CPU_INITIAL_FAILURES_RECHECK.log'
    if log.exists():raise FileExistsError(log)
    start=time.time()
    with log.open('w') as out:
        result=subprocess.run(command,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,timeout=900)
    receipt={'scope':'recheck initially failing cases; not a second complete suite',
        'selected_count':len(selected),'command':command,'renamed_cases':mappings,
        'exit_code':result.returncode,'wall_s':time.time()-start}
    (EVIDENCE/'CPU_INITIAL_FAILURES_RECHECK_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='command'},indent=2),flush=True)
    print('\n'.join(log.read_text().splitlines()[-12:]),flush=True)
    return result.returncode


if __name__=='__main__':raise SystemExit(main())
