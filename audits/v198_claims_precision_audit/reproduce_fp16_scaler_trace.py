"""Diagnostic-only AMP GradScaler scale trace without editing frozen learner/runner.

Pass the exact run_v151_episode_rollout.py CLI args after this script. The
runner's intentional early-stop (11k episodes not reached) may exit 1; trace
writes in finally. Trace records loss-scaler decisions, not policy quality.
"""
from __future__ import annotations
import json
from pathlib import Path
import runpy
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gpu'))
TRACE=ROOT/'reports/v198_claims_precision_audit/matd3_fp16_scaler_trace.json'
records=[]
_original=torch.amp.GradScaler.update

def _instrumented(self,*args,**kwargs):
    before=float(self.get_scale())
    value=_original(self,*args,**kwargs)
    after=float(self.get_scale())
    records.append({'update_call':len(records)+1,'loss_scale_before':before,'loss_scale_after':after,
                    'scale_reduced':after<before})
    return value

torch.amp.GradScaler.update=_instrumented
sys.argv=[str(ROOT/'scripts/gpu/run_v151_episode_rollout.py'),*sys.argv[1:]]
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
finally:
    TRACE.parent.mkdir(parents=True,exist_ok=True)
    TRACE.write_text(json.dumps({'note':'Each reduction is GradScaler reacting to detected nonfinite gradients; not evidence of optimizer corruption',
                                 'steps':records,'total_scaler_updates':len(records),
                                 'scale_reduction_events':sum(x['scale_reduced'] for x in records)},indent=2)+'\n')
