"""Post-update gradient diagnostics that understand AMP loss-scale backoff.

An AMP GradScaler may legitimately skip an optimizer step and lower its scale
when scaled gradients overflow. V161's fail-closed forensic probe checked
post-update raw gradients and aborted *after* GradScaler safely handled it.

This wrapper never changes learner parameters, optimizer operations, rewards,
replay, or policy actions. Ordinary FP32 diagnostics remain fail-closed. It
records every AMP backoff and non-finite raw gradient instead of mislabeling
an expected AMP recovery as failed training. The full train goal still governs
SUCCESS/FAIL status and is never overridden.
"""
from __future__ import annotations
import math
from scripts.gpu.v161_optimizer_forensics import gradient_metrics


def gradient_metrics_amp_aware(learner, *, actor_updated: bool) -> dict[str, float]:
    scaler=getattr(learner,'_v196_grad_scaler',None)
    if scaler is None:
        return gradient_metrics(learner,actor_updated=actor_updated)
    after=float(scaler.get_scale())
    prior=float(getattr(learner,'_v198_forensics_prior_scale',after))
    if not (math.isfinite(prior) and math.isfinite(after) and prior>0 and after>0):
        raise FloatingPointError('nonfinite AMP loss scale in forensic probe')
    learner._v198_forensics_prior_scale=after
    backoff=after<prior
    out={'amp_gradscaler_scale_before':prior,'amp_gradscaler_scale_after':after,
         'amp_gradscaler_backoff':float(backoff)}
    try:
        out.update(gradient_metrics(learner,actor_updated=actor_updated))
    except FloatingPointError as exc:
        if not backoff or str(exc)!='nonfinite optimizer gradient norm':
            raise
        # Do NOT fill critic_grad_norm_l2 with an artificial finite value.
        # V138 ForensicJournal accepts sparse optional metrics per step.
        out['amp_raw_grad_nonfinite_with_backoff']=1.0
        out['actor_grad_updated']=float(bool(actor_updated))
    else:
        out['amp_raw_grad_nonfinite_with_backoff']=0.0
    return out
