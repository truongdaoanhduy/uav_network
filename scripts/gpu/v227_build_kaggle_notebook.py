#!/usr/bin/env python3
"""Generate V227 Kaggle notebook (failed 377233004 -> real V200 FP32 replay gate).

Keep the full V226 train/dual-GPU pool/paired Val100/best Test1000 flow.
Only change source pin/provenance, preflight diagnostic, and run paths.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from scripts.gpu.v226_build_kaggle_notebook import build as previous_build,edit
BRANCH='experiment/v227-kaggle-t4x2-fp32-preflight-fix-20261202'


def build(*,commit:str,branch:str=BRANCH)->dict:
    if branch!=BRANCH:raise ValueError('V227 notebook requires the exact dedicated experiment branch')
    nb=previous_build(commit=commit)
    assert len(nb['cells'])==9
    def source(i):return ''.join(nb['cells'][i]['source'])
    def setsource(i,text):nb['cells'][i]['source']=text.splitlines(keepends=True)
    intro=source(0)
    intro=intro.replace('UAV V226','UAV V227').replace('V226 validates','V227 validates')
    intro += ('\n**V227 fixes Kaggle `scriptVersionId=377233004`:** original V173 cold preflight '
              'hard-coded R1,024,000 for the old V196 dual T4 profile. The explicit V200 '
              'FP32 pilot uses R524,288 on T4×2 and is now checked against the V200 '
              'budget matrix with the real dual-GPU memory+disk preflight still enabled. '
              'No learner/MDP/FP32 changes. Validation on Vast used a simulated second '
              'card for preflight only; full 2×T4 Train20k/Val/Test remains unverified.\n')
    setsource(0,intro)
    conf=source(1)
    conf=edit(conf,"SOURCE_BRANCH = 'experiment/v226-kaggle-377221285-pipcheck-hotfix-20261202'",
              f"SOURCE_BRANCH = '{branch}'")
    conf=edit(conf,"ROOT = Path('/kaggle/working/uav_network_v226_pinned')",
              "ROOT = Path('/kaggle/working/uav_network_v227_pinned')")
    conf=edit(conf,"RUNS = Path('/kaggle/working/uav_v226_fullflow_runs')",
              "RUNS = Path('/kaggle/working/uav_v227_fullflow_runs')")
    setsource(1,conf)
    install=source(3)
    install=edit(install,"INSTALL_LOG=RUNS/'V225_install.log'","INSTALL_LOG=RUNS/'V227_install.log'")
    install=edit(install,"RUNS/'V226_host_pip_check_advisory.log'",
                 "RUNS/'V227_host_pip_check_advisory.log'")
    setsource(3,install)
    gate=source(5)
    gate=edit(gate,"print('V195+V225 tracker gates and V226 dependency bootstrap: PASS')",
              "print('V195+V225 tracker gates and V226 dependency bootstrap: PASS')\n"
              "print('V227 V200 FP32 replay compatibility preflight: START')")
    gate=edit(gate,'launcher.disk_preflight(args)   # Real dual-GPU + FP32 replay-memory + disk budget check',
              'launcher.disk_preflight(args)   # V227 V200 R524288 + REAL T4x2 + FP32 memory/disk checks\n'
              "print('V227 FULL PREFLIGHT PASS: V200 replay budget, learner GPU memory, checkpoint disk')")
    setsource(5,gate)
    full=source(6)
    full=edit(full,"RUN_DIR/'V226_FULLFLOW_STATUS.json'","RUN_DIR/'V227_FULLFLOW_STATUS.json'")
    setsource(6,full)
    final=source(7)
    final=edit(final,'V226 FULLFLOW: COMPLETE','V227 FULLFLOW: COMPLETE')
    setsource(7,final)
    outro=source(8).replace('`V225_FULLFLOW_STATUS.json`','`V227_FULLFLOW_STATUS.json`')
    setsource(8,outro)
    nb['metadata']['v227_kaggle_failure_version']='377233004'
    nb['metadata']['v227_source_commit']=commit
    nb['metadata']['v227_v200_fp32_preflight_strict']=True
    return nb


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--commit',default=None)
    a=p.parse_args()
    commit=a.commit or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    nb=build(commit=commit)
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'v227-cell-{i}','exec')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    try:
        import nbformat
        nbformat.validate(nbformat.read(a.output,as_version=4))
    except ImportError:pass
    print('V227_NOTEBOOK_VALID',a.output,'pinned',commit,'cells',len(nb['cells']))


if __name__=='__main__':main()
