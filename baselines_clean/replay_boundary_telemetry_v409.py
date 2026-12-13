"""V409: one batched D2H replay telemetry read, without GPU FP64 arithmetic.

Integer counters remain exact int64. The sole FP32 ratio is bit-cast to
int32 then packed into int64 so it shares ONE host transfer with counters.
"""
from __future__ import annotations
import struct
import torch

@torch.no_grad()
def read_boundary_telemetry_v409(ring) -> dict[str,float]:
    ratio = ring.last_valid_sample_ratio.to(dtype=torch.float32).contiguous()
    packed=torch.stack([
        ring._boundary_ptr.to(dtype=torch.int64),
        ring.boundary_overflow_count.to(dtype=torch.int64),
        ratio.view(torch.int32).to(dtype=torch.int64),
        ring._stat_samples_drawn.to(dtype=torch.int64),
        ring._stat_pre_resample_overwritten.to(dtype=torch.int64),
        ring._stat_post_resample_invalid.to(dtype=torch.int64),
    ]).cpu().tolist()
    ptr,overflow,ratio_bits,drawn,pre,post=packed
    ratio_f32=struct.unpack('<f',struct.pack('<I',int(ratio_bits)&0xffffffff))[0]
    denom=max(drawn,1)
    return {
        "boundary_capacity":float(ring.boundary_capacity),
        "boundary_ptr":float(ptr),
        "boundary_overflow_count":float(overflow),
        "boundary_utilization":float(ptr)/float(ring.boundary_capacity),
        "last_valid_sample_ratio":float(ratio_f32),
        "samples_drawn":float(drawn),
        "pre_resample_overwritten_rate":float(pre)/denom,
        "post_resample_invalid_rate":float(post)/denom,
    }
