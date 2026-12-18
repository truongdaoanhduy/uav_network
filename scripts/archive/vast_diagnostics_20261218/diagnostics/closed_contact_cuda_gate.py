"""Release each CUDA process before the next verification stage."""
from pathlib import Path
import subprocess
b=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
py='/root/uav-v421-venv/bin/python'
root='/root/uav-v421-contact'
subprocess.run([py,str(b/'closed_contact_cuda_gate_child.py')],cwd=root,check=True)
subprocess.run([py,'scripts/maintenance/verify_cuda_resume_v420.py','--output',str(b/'cuda_resume_int64_clock')],cwd=root,check=True)
