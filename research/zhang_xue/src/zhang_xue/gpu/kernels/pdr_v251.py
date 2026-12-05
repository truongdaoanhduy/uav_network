"""Exact cohort tracking for once-per-second GCS-destined DATA offers.

Sequence identity survives MAC retries and hop forwarding. A bounded per-source
registry suffices because packets are ineligible for delivery at expiry; adding
a second live offer to the same bucket explicitly invalidates the audit.
"""
from zhang_xue.gpu.state_v67 import (
    HAS_WARP, PDR_BUCKET_US, PDR_RING_V67, PKT_TTL_US, NetworkBuffersV67, wp,
)

if HAS_WARP:
    @wp.func
    def pdr_offer_v251(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
        born = expiry - PKT_TTL_US
        bucket = (born / PDR_BUCKET_US) % PDR_RING_V67
        wp.atomic_add(s.pdr_gcs_offered, e, 1)
        if seq <= 0 or s.pdr_expiry[e, src, bucket] > born:
            s.pdr_invalid[e, src] = wp.uint8(1)
        s.pdr_seq[e, src, bucket] = seq
        s.pdr_expiry[e, src, bucket] = expiry

    @wp.func
    def pdr_receive_v251(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
        if seq <= 0 or s.now[e] >= expiry:
            return
        born = expiry - PKT_TTL_US
        bucket = (born / PDR_BUCKET_US) % PDR_RING_V67
        prior = s.pdr_seq[e, src, bucket]
        if (prior != seq and prior != -seq) or s.pdr_expiry[e, src, bucket] != expiry:
            s.pdr_invalid[e, src] = wp.uint8(1)
        elif prior == seq:
            s.pdr_seq[e, src, bucket] = -seq
            wp.atomic_add(s.pdr_gcs_received, e, 1)
