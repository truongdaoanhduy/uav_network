#!/usr/bin/env python3
"""Opt-in V217 zero-training-change observer layered on V214 exact probe."""
import os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in (str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')):
    if p not in sys.path:sys.path.insert(0,p)
import scripts.gpu.v214_observe_runner as v214
from scripts.gpu.v217_critic_null_gradient import SNAPS,diagnostic
from scripts.gpu.v214_readonly_probe import emit_jsonl
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3,IndependentBMMMASAC
LOGDIR=Path(os.environ['V217_LOG_DIR'])
assert LOGDIR.is_dir()
def hook(cls):
    old=cls.update
    def do(self,batch):
        ret=old(self,batch)
        if int(self.updates) in SNAPS:
            # Do not call sample, backward, zero_grad or RNG.
            emit_jsonl(LOGDIR/'V217_TRAINED_CRITIC_NULL_GRADIENT.jsonl',
                       diagnostic(self,batch,n_samples=64))
        return ret
    cls.update=do
for cls in (IndependentBMMMATD3,IndependentBMMMASAC):hook(cls)
if __name__=='__main__':
    sys.argv[0]=str(ROOT/'scripts/gpu/run_v151_episode_rollout.py')
    runpy.run_path(sys.argv[0],run_name='__main__')
