#!/usr/bin/env python3
"""Generate V226 fixed full-flow Kaggle UI from frozen V225 notebook template.

Only notebook bootstrap / provenance changes. MATD3 learner, V157, 2 GPU and
full-flow checkpoint evaluation logic remain byte-for-byte unchanged.
"""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
TEMPLATE=ROOT/'notebooks/UAV_V225_KAGGLE_UI_TEMPLATE.ipynb.json'
BRANCH='experiment/v226-kaggle-377221285-pipcheck-hotfix-20261202'


def edit(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f'Expected exactly one occurrence of {old!r}; got {text.count(old)}')
    return text.replace(old,new,1)


def build(*,commit:str,branch:str=BRANCH):
    if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('Require an exact 40-digit pinned git commit')
    if not branch.startswith('experiment/v226-'):
        raise ValueError('Require dedicated experiment/v226-* branch')
    nb=json.loads(TEMPLATE.read_text(encoding='utf-8'))
    if len(nb['cells'])!=9:
        raise ValueError('Unexpected frozen V225 notebook cells')
    intro=''.join(nb['cells'][0]['source'])
    intro=intro.replace('# UAV V225', '# UAV V226',1)
    intro += ('\n**Fix Kaggle 377221285:** the previous notebook ran a fatal system-wide '
              '`pip check`, which exits 1 on Kaggle preinstalled optional packages '
              'after successful project pip installation. V226 validates exact UAV '
              'runtime pins/imports and archives all unrelated host-package conflicts '
              'as advisory evidence instead. It does NOT change algorithm, precision, '
              'reward, action or scenario.\n')
    nb['cells'][0]['source']=intro.splitlines(keepends=True)
    conf=''.join(nb['cells'][1]['source'])
    conf=edit(conf,"SOURCE_COMMIT = 'bb707ccfaed6cefcf23f62f171340f1f1a474616'",
              f"SOURCE_COMMIT = '{commit}'")
    conf=edit(conf,"SOURCE_BRANCH = 'experiment/v225-kaggle-376600008-tracker-fp32-20261202'",
              f"SOURCE_BRANCH = '{branch}'")
    conf=edit(conf,"ROOT = Path('/kaggle/working/uav_network_v225_pinned')",
              "ROOT = Path('/kaggle/working/uav_network_v226_pinned')")
    conf=edit(conf,"RUNS = Path('/kaggle/working/uav_v225_fullflow_runs')",
              "RUNS = Path('/kaggle/working/uav_v226_fullflow_runs')")
    nb['cells'][1]['source']=conf.splitlines(keepends=True)
    install=''.join(nb['cells'][3]['source'])
    old="""subprocess.run([sys.executable,'-m','pip','check'],check=True)
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'research/zhang_xue/src'),os.environ.get('PYTHONPATH','')])"""
    new="""# Kaggle Python3.13 preinstalls many OPTIONAL libraries (e.g. torchvision 0.26)
# that are incompatible with our pinned torch 2.7.1. A GLOBAL fatal pip check
# caused scriptVersionId=377221285 to fail BEFORE the first GPU training step.
# The project still fails closed for any missing/drifted REQUIRED dependency.
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'research/zhang_xue/src'),os.environ.get('PYTHONPATH','')])
from scripts.gpu.v226_dependency_gate import (verify_project_pins,
    smoke_import_runtime,audit_host_pip_check)
project_pins = verify_project_pins()
smoke_import_runtime()
host_audit = audit_host_pip_check(RUNS/'V226_host_pip_check_advisory.log',python=sys.executable)
if host_audit['exit_code']:
    print('INFO: Kaggle global optional-package conflicts logged at',host_audit['log_file'])
    print('Not a UAV runtime error: all project pins and critical imports verified.')
print('Project package version/import gates: PASS', project_pins)"""
    install=edit(install,old,new)
    install=edit(install,'Install + imports + hash check: PASS',
                 'Install + exact project pins/imports + hash check: PASS')
    nb['cells'][3]['source']=install.splitlines(keepends=True)
    validation=''.join(nb['cells'][5]['source'])
    validation=edit(validation,"plan=launcher.plan(args,'matd3',RUN_DIR,'v225_matd3_shared_44')",
                    "import uuid\nplan=launcher.plan(args,'matd3',RUN_DIR,'v226'+uuid.uuid4().hex[:12])")
    validation=edit(validation,"print('V195+V225 KAGGLE_FAILED_376600008_TRACKER_REGRESSION: PASS')",
                    "print('V195+V225 tracker gates and V226 dependency bootstrap: PASS')")
    nb['cells'][5]['source']=validation.splitlines(keepends=True)
    running=''.join(nb['cells'][6]['source'])
    running=edit(running,"RUN_DIR/'V225_FULLFLOW_STATUS.json'","RUN_DIR/'V226_FULLFLOW_STATUS.json'")
    nb['cells'][6]['source']=running.splitlines(keepends=True)
    outputs=''.join(nb['cells'][7]['source'])
    outputs=outputs.replace('V225 FULLFLOW','V226 FULLFLOW')
    nb['cells'][7]['source']=outputs.splitlines(keepends=True)
    nb['metadata']['v226_kaggle_log_version']='377221285'
    nb['metadata']['v226_source_commit']=commit
    nb['metadata']['v226_original_learner_untouched']=True
    return nb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--branch',default=BRANCH)
    parser.add_argument('--commit',default=None)
    a=parser.parse_args()
    commit=a.commit or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    nb=build(commit=commit,branch=a.branch)
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'Kaggle-cell-{i}','exec')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    try:
        import nbformat
        nbformat.validate(nbformat.read(a.output,as_version=4))
    except ImportError:pass
    print('NOTEBOOK_VALID_PYTHON',a.output,'source_commit',commit,'cells',len(nb['cells']))


if __name__=='__main__':main()
