"""Invoke the packaged reproduction script; measurement paths stay outside source."""
import os,runpy,sys
from pathlib import Path
root=Path('/root/uav-v421-4000-lossless')
algo=os.environ.get('V421_PROBE_ALGO','matd3')
sys.argv=[str(root/'scripts/maintenance/verify_lossless_replay_cuda_v421.py'),
 '--algo',algo,'--output','/root/V421_ROOTCAUSE_EVIDENCE_20261217/replay_full_boundary_gpu_'+algo+'.json']
runpy.run_path(sys.argv[0],run_name='__main__')
