"""Validate a public host reset mask before narrowing its integer dtype."""
import numpy as np


def checked_reset_mask(done, envs):
    a = np.ones(envs, dtype=np.uint8) if done is None else np.asarray(done)
    if a.shape != (envs,):
        raise ValueError(f"done mask must have shape ({envs},), got {a.shape}")
    if a.dtype.kind not in "biu" or np.any((a != 0) & (a != 1)):
        raise ValueError("done mask must contain only boolean or integer 0/1 values")
    return a.astype(np.uint8, copy=False)
