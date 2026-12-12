"""Exact cohort tracking for once-per-second GCS-destined DATA offers.

Sequence identity survives MAC retries and hop forwarding. A bounded per-source
registry suffices for once-per-step GCS generation. V329 source DSDV credits
a frame that finished reception after expiration if it was admitted before
expiry; custom legacy/PEER delivery continues to enforce receipt-time TTL.
Adding a second live offer to the same bucket explicitly invalidates the audit.
"""
from zhang_xue.gpu.state_v67 import (
    HAS_WARP, PDR_BUCKET_US, PDR_RING_V67, PDR_RING_V308, PDR_RING_MASK_V308, PKT_TTL_US, NetworkBuffersV67, wp,
)

if HAS_WARP:
    @wp.func
    def _legacy_bucket_v395(born:int)->int:
        q=born//PDR_BUCKET_US
        return ((q%PDR_RING_V67)+PDR_RING_V67)%PDR_RING_V67

    @wp.func
    def pdr_register_admitted_v384(s: NetworkBuffersV67, e: int, src: int,
                                   seq: int, expiry: int):
        """Track only MAC-admitted packets as receivable cohort identities.

        Application queue-full offers still count in pdr_gcs_offered so losses
        decrease end-to-end PDR, but cannot poison live ring dedup state.
        """
        born = expiry - PKT_TTL_US
        if s.pdr_cohort_v308_enabled[e] != 0:
            idx = s.pdr_offer_idx[e, src]
            slot = idx & PDR_RING_MASK_V308
            s.pdr_offer_idx[e, src] = idx + 1
            if seq <= 0 or idx < 0 or (s.pdr_seq_v308[e, src, slot] > 0 and s.pdr_expiry_v308[e, src, slot] > born):
                s.pdr_invalid[e, src] = wp.uint8(1)
            s.pdr_seq_v308[e, src, slot] = seq
            s.pdr_expiry_v308[e, src, slot] = expiry
            return
        bucket = _legacy_bucket_v395(born)
        if seq <= 0 or (s.pdr_seq[e, src, bucket] > 0 and s.pdr_expiry[e, src, bucket] > born):
            s.pdr_invalid[e, src] = wp.uint8(1)
        s.pdr_seq[e, src, bucket] = seq
        s.pdr_expiry[e, src, bucket] = expiry

    @wp.func
    def pdr_offer_v251(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
        # Source benchmark and direct PDR fixtures use this legacy API for a
        # guaranteed admitted offer. Caller accounts one generated offer.
        wp.atomic_add(s.pdr_gcs_offered, e, 1)
        pdr_register_admitted_v384(s, e, src, seq, expiry)

    @wp.func
    def pdr_receive_v251(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
        _pdr_receive_v329(s, e, src, seq, expiry, 0)

    @wp.func
    def pdr_receive_source_v329(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
        # Pinned DSDV credits PHY-decoded DATA even when its timestamp expires
        # during transit; source does not apply an application deadline at RX.
        _pdr_receive_v329(s, e, src, seq, expiry, 1)

    @wp.func
    def _pdr_receive_v329(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int, allow_late: int):
        if seq <= 0 or (allow_late == 0 and s.now[e] >= expiry):
            return
        if s.pdr_cohort_v308_enabled[e] != 0:
            total = s.pdr_offer_idx[e, src]
            count = wp.min(total, PDR_RING_V308)
            for back in range(count):
                slot = (total - 1 - back) & PDR_RING_MASK_V308
                prior = s.pdr_seq_v308[e, src, slot]
                if (prior == seq or prior == -seq) and s.pdr_expiry_v308[e, src, slot] == expiry:
                    if prior == seq:
                        s.pdr_seq_v308[e, src, slot] = -seq
                        wp.atomic_add(s.pdr_gcs_received, e, 1)
                    return
            s.pdr_invalid[e, src] = wp.uint8(1)
            return
        born = expiry - PKT_TTL_US
        bucket = _legacy_bucket_v395(born)
        prior = s.pdr_seq[e, src, bucket]
        if (prior != seq and prior != -seq) or s.pdr_expiry[e, src, bucket] != expiry:
            s.pdr_invalid[e, src] = wp.uint8(1)
        elif prior == seq:
            s.pdr_seq[e, src, bucket] = -seq
            wp.atomic_add(s.pdr_gcs_received, e, 1)
