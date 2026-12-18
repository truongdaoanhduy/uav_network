"""Run separate CUDA processes so every gate releases its GPU state."""
from pathlib import Path
import os,subprocess
root=Path('/root/uav-v421-pool4000')
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
python='/root/uav-v421-venv/bin/python'
subprocess.run([python,str(base/'stress4000_all_active_child.py')],cwd=root,check=True)
subprocess.run([python,'scripts/maintenance/verify_cuda_resume_v420.py',
    '--output',str(base/'cuda_resume_current_source')],cwd=root,check=True)
