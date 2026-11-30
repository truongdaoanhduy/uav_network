#!/usr/bin/env python3
"""Export V182 Kaggle notebook: pip editable install from the repo root."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / 'notebooks/UAV_V182_E4096_B8192_R500K_KAGGLE_PIP_CWD.ipynb.json'
DEFAULT = ROOT / 'outputs/UAV_V182_E4096_B8192_R500K_KAGGLE_PIP_CWD.ipynb'


def export(destination: Path = DEFAULT) -> Path:
    nb = json.loads(TEMPLATE.read_text(encoding='utf-8'))
    if nb.get('nbformat') != 4 or len(nb.get('cells', [])) < 6:
        raise ValueError('invalid notebook structure')
    for index, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'v182-cell-{index}', 'exec')
    dest = Path(destination)
    if dest.suffix != '.ipynb':
        raise ValueError('must export .ipynb')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=DEFAULT)
    args=p.parse_args()
    print('EXPORTED',export(args.output))
