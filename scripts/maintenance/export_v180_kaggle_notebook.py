#!/usr/bin/env python3
"""Export the audited Kaggle notebook from tracked JSON template.

Keep generated .ipynb out of source: release-scope v60 invariant forbids
tracking notebooks. The Kaggle UI artifact has identical code cells.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
TEMPLATE=ROOT/"notebooks/UAV_V180_E4096_B8192_DUAL_GPU_KAGGLE_UI.ipynb.json"
DEFAULT=ROOT/"outputs/UAV_V180_E4096_B8192_DUAL_GPU_KAGGLE_UI.ipynb"


def export(destination:Path=DEFAULT)->Path:
    nb=json.loads(TEMPLATE.read_text(encoding="utf-8"))
    if (nb.get("nbformat")!=4 or len(nb.get("cells",[]))<6
        or not all(c.get("cell_type") in ("markdown","code") for c in nb["cells"])):
        raise ValueError("Invalid Kaggle UI template")
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            compile("".join(cell["source"]),str(TEMPLATE),"exec")
    dst=Path(destination)
    if dst.suffix!=".ipynb":
        raise ValueError("Destination must have .ipynb extension")
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    return dst


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DEFAULT)
    args=p.parse_args()
    print("EXPORTED",export(args.output))

if __name__=="__main__":
    main()
