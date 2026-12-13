"""D5-08 alive-only AoI and D5-09 independent KPI evaluation boundary.

All operations are pure Torch tensor arithmetic on the input device.
Never perform .item(), bool(tensor), .cpu() or host-wide synchronization here.
"""
from __future__ import annotations
import torch


def mean_blackout_age_alive_v404(age_steps:torch.Tensor,alive:torch.Tensor):
    """Return per-world mean age of living UAVs and valid UAV count.

    Empty populations have a stored neutral 0 plus separate count=0,
    allowing consumers to publish None instead of a fabricated age.
    """
    if age_steps.shape != alive.shape or age_steps.ndim!=2:
        raise ValueError("AoI and alive mask must match (E,N)")
    keep=alive!=0  # Normalize uint8 masks with non-unit truth values.
    count=keep.to(torch.float32).sum(dim=-1)
    # torch.where must precede reduction: NaN * 0.0 is still NaN.
    age=torch.where(keep,age_steps.to(torch.float32),
                    torch.zeros_like(age_steps,dtype=torch.float32))
    value=age.sum(dim=-1)/count.clamp_min(1.0)
    return value,count


def metric_active_v404(active_ep:torch.Tensor,step:int,offer_cutoff:int):
    """PDR drain tail advances network state without attributing task KPIs."""
    return active_ep.to(torch.float32)*(1.0 if step<offer_cutoff else 0.0)
