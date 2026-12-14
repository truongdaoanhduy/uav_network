"""Exact route masking, including a device-only SILENT fallback."""
import torch


def masked_logits_v418(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    # A finite sentinel can outrank an extreme but valid FP32 score.
    # Keep at least SILENT valid so an all-invalid row cannot softmax NaN.
    safe = valid.to(dtype=torch.bool).clone()
    safe[..., 0] |= ~safe.any(dim=-1)
    return logits.masked_fill(~safe, -float('inf'))
