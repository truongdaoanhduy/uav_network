#!/usr/bin/env python3
"""Export V184 Kaggle notebook with persistent W&B run-table metadata."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
TEMPLATE=ROOT/'notebooks/UAV_V184_E4096_B8192_R500K_KAGGLE_METADATA.ipynb.json'
DEFAULT=ROOT/'outputs/UAV_V184_E4096_B8192_R500K_KAGGLE_METADATA.ipynb'


def export(dest:Path=DEFAULT)->Path:
    nb=json.loads(TEMPLATE.read_text(encoding='utf-8'))
    if nb.get('nbformat')!=4 or len(nb.get('cells',[]))<6:
        raise ValueError('Invalid V184 notebook')
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'V184-cell-{i}','exec')
    dest=Path(dest)
    if dest.suffix!='.ipynb':raise ValueError('Must export .ipynb')
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=DEFAULT)
    args=p.parse_args()
    print('EXPORTED',export(args.output))
