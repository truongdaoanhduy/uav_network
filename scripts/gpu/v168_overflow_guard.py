"""Fail-closed Warp MAC overflow check shared by rollout entrypoints."""
from __future__ import annotations


def require_no_warp_overflow(world, vector_step: int) -> None:
    """Reject any sticky Warp packet/event/gen overflow before selective auto reset."""
    import warp as wp

    count = int(wp.to_torch(world.network.data["overflow"]).sum().item())
    if count:
        raise RuntimeError(
            f"Warp packet event/gen overflow at vector_step={vector_step}: "
            f"{count} events before selective auto-reset"
        )
