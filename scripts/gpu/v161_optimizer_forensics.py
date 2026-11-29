"""Opt-in (ForensicJournal only) post-backward gradient norm diagnostics.

This does NOT change parameters, gradient values, losses, optimizer steps,
clipping, replay, or the frozen scenario. Report gradients *as stored at end of
update()*, before the next zero_grad(), with actor omitted on MATD3 delay steps.
"""
from __future__ import annotations
import math


def gradient_metrics(learner, *, actor_updated: bool) -> dict[str, float]:
    import torch

    def collect(groups):
        grad_list=[]
        for group in groups:
            for p in group.parameters():
                if p.grad is not None:
                    grad_list.append(p.grad.detach())
        if not grad_list:
            return 0.0, 0
        # Use foreach kernels where possible to reduce Python/CUDA synchronizations.
        component_norms=torch._foreach_norm(grad_list,ord=2)
        total=torch.linalg.vector_norm(torch.stack(component_norms))
        val=float(total.item())
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite optimizer gradient norm")
        return val,len(grad_list)

    critics=[*getattr(learner,"critics_q1",()),*getattr(learner,"critics_q2",())]
    critic_norm,critic_count=collect(critics)
    if critic_count==0:
        raise ValueError("missing critic gradients after optimizer update")
    metrics={"critic_grad_norm_l2":critic_norm,
             "critic_grad_tensors":float(critic_count),
             "actor_grad_updated":float(bool(actor_updated))}
    if actor_updated:
        actor_norm,actor_count=collect(getattr(learner,"actors",()))
        if actor_count==0:
            raise ValueError("actor loss reported but actor gradients missing")
        metrics["actor_grad_norm_l2"]=actor_norm
        metrics["actor_grad_tensors"]=float(actor_count)
    return metrics
