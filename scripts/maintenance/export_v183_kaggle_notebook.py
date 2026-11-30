#!/usr/bin/env python3
"""Export V183 Kaggle dual-T4 exact-FP32 replay auto-memory notebook."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
TEMPLATE=ROOT/'notebooks/UAV_V183_E4096_B8192_R500K_KAGGLE_AUTO_MEMORY.ipynb.json'
DEFAULT=ROOT/'outputs/UAV_V183_E4096_B8192_R500K_KAGGLE_AUTO_MEMORY.ipynb'


def export(destination:Path=DEFAULT)->Path:
    nb=json.loads(TEMPLATE.read_text(encoding='utf-8'))
    if nb.get('nbformat')!=4 or len(nb.get('cells',[]))<6:
        raise ValueError('Invalid V183 Kaggle notebook')
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'V183cell{i}','exec')
    destination=Path(destination)
    if destination.suffix!='.ipynb':raise ValueError('Notebook must end in .ipynb')
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    return destination


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=DEFAULT)
    args=p.parse_args()
    print('EXPORTED',export(args.output))
