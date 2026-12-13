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
    def pdr_register_admitted_v384(nb_pdr_cohort_v308_enabled: wp.array(dtype=wp.int32),nb_pdr_expiry: wp.array3d(dtype=wp.int32),nb_pdr_expiry_v308: wp.array3d(dtype=wp.int32),nb_pdr_invalid: wp.array2d(dtype=wp.uint8),nb_pdr_offer_idx: wp.array2d(dtype=wp.int32),nb_pdr_seq: wp.array3d(dtype=wp.int32),nb_pdr_seq_v308: wp.array3d(dtype=wp.int32), e: int, src: int,
                                   seq: int, expiry: int):
        """Track only MAC-admitted packets as receivable cohort identities.

        Application queue-full offers still count in pdr_gcs_offered so losses
        decrease end-to-end PDR, but cannot poison live ring dedup state.
        """
        born = expiry - PKT_TTL_US
        if nb_pdr_cohort_v308_enabled[e] != 0:
            idx = nb_pdr_offer_idx[e, src]
            slot = idx & PDR_RING_MASK_V308
            nb_pdr_offer_idx[e, src] = idx + 1
            if seq <= 0 or idx < 0 or (nb_pdr_seq_v308[e, src, slot] > 0 and nb_pdr_expiry_v308[e, src, slot] > born):
                nb_pdr_invalid[e, src] = wp.uint8(1)
            nb_pdr_seq_v308[e, src, slot] = seq
            nb_pdr_expiry_v308[e, src, slot] = expiry
            return
        bucket = _legacy_bucket_v395(born)
        if seq <= 0 or (nb_pdr_seq[e, src, bucket] > 0 and nb_pdr_expiry[e, src, bucket] > born):
            nb_pdr_invalid[e, src] = wp.uint8(1)
        nb_pdr_seq[e, src, bucket] = seq
        nb_pdr_expiry[e, src, bucket] = expiry

    @wp.func
    def pdr_offer_v251(nb_pdr_cohort_v308_enabled: wp.array(dtype=wp.int32),nb_pdr_expiry: wp.array3d(dtype=wp.int32),nb_pdr_expiry_v308: wp.array3d(dtype=wp.int32),nb_pdr_gcs_offered: wp.array(dtype=wp.int32),nb_pdr_invalid: wp.array2d(dtype=wp.uint8),nb_pdr_offer_idx: wp.array2d(dtype=wp.int32),nb_pdr_seq: wp.array3d(dtype=wp.int32),nb_pdr_seq_v308: wp.array3d(dtype=wp.int32), e: int, src: int, seq: int, expiry: int):
        # Source benchmark and direct PDR fixtures use this legacy API for a
        # guaranteed admitted offer. Caller accounts one generated offer.
        wp.atomic_add(nb_pdr_gcs_offered, e, 1)
        pdr_register_admitted_v384(nb_pdr_cohort_v308_enabled,nb_pdr_expiry,nb_pdr_expiry_v308,nb_pdr_invalid,nb_pdr_offer_idx,nb_pdr_seq,nb_pdr_seq_v308, e, src, seq, expiry)

    @wp.func
    def pdr_receive_v251(nb_now: wp.array(dtype=wp.int32),nb_pdr_cohort_v308_enabled: wp.array(dtype=wp.int32),nb_pdr_expiry: wp.array3d(dtype=wp.int32),nb_pdr_expiry_v308: wp.array3d(dtype=wp.int32),nb_pdr_gcs_received: wp.array(dtype=wp.int32),nb_pdr_invalid: wp.array2d(dtype=wp.uint8),nb_pdr_offer_idx: wp.array2d(dtype=wp.int32),nb_pdr_seq: wp.array3d(dtype=wp.int32),nb_pdr_seq_v308: wp.array3d(dtype=wp.int32), e: int, src: int, seq: int, expiry: int):
        _pdr_receive_v329(nb_now,nb_pdr_cohort_v308_enabled,nb_pdr_expiry,nb_pdr_expiry_v308,nb_pdr_gcs_received,nb_pdr_invalid,nb_pdr_offer_idx,nb_pdr_seq,nb_pdr_seq_v308, e, src, seq, expiry, 0)

    @wp.func
    def pdr_receive_source_v329(nb_now: wp.array(dtype=wp.int32),nb_pdr_cohort_v308_enabled: wp.array(dtype=wp.int32),nb_pdr_expiry: wp.array3d(dtype=wp.int32),nb_pdr_expiry_v308: wp.array3d(dtype=wp.int32),nb_pdr_gcs_received: wp.array(dtype=wp.int32),nb_pdr_invalid: wp.array2d(dtype=wp.uint8),nb_pdr_offer_idx: wp.array2d(dtype=wp.int32),nb_pdr_seq: wp.array3d(dtype=wp.int32),nb_pdr_seq_v308: wp.array3d(dtype=wp.int32), e: int, src: int, seq: int, expiry: int):
        # Pinned DSDV credits PHY-decoded DATA even when its timestamp expires
        # during transit; source does not apply an application deadline at RX.
        _pdr_receive_v329(nb_now,nb_pdr_cohort_v308_enabled,nb_pdr_expiry,nb_pdr_expiry_v308,nb_pdr_gcs_received,nb_pdr_invalid,nb_pdr_offer_idx,nb_pdr_seq,nb_pdr_seq_v308, e, src, seq, expiry, 1)

    @wp.func
    def _pdr_receive_v329(nb_now: wp.array(dtype=wp.int32),nb_pdr_cohort_v308_enabled: wp.array(dtype=wp.int32),nb_pdr_expiry: wp.array3d(dtype=wp.int32),nb_pdr_expiry_v308: wp.array3d(dtype=wp.int32),nb_pdr_gcs_received: wp.array(dtype=wp.int32),nb_pdr_invalid: wp.array2d(dtype=wp.uint8),nb_pdr_offer_idx: wp.array2d(dtype=wp.int32),nb_pdr_seq: wp.array3d(dtype=wp.int32),nb_pdr_seq_v308: wp.array3d(dtype=wp.int32), e: int, src: int, seq: int, expiry: int, allow_late: int):
        if seq <= 0 or (allow_late == 0 and nb_now[e] >= expiry):
            return
        if nb_pdr_cohort_v308_enabled[e] != 0:
            total = nb_pdr_offer_idx[e, src]
            count = wp.min(total, PDR_RING_V308)
            for back in range(count):
                slot = (total - 1 - back) & PDR_RING_MASK_V308
                prior = nb_pdr_seq_v308[e, src, slot]
                if (prior == seq or prior == -seq) and nb_pdr_expiry_v308[e, src, slot] == expiry:
                    if prior == seq:
                        nb_pdr_seq_v308[e, src, slot] = -seq
                        wp.atomic_add(nb_pdr_gcs_received, e, 1)
                    return
            nb_pdr_invalid[e, src] = wp.uint8(1)
            return
        born = expiry - PKT_TTL_US
        bucket = _legacy_bucket_v395(born)
        prior = nb_pdr_seq[e, src, bucket]
        if (prior != seq and prior != -seq) or nb_pdr_expiry[e, src, bucket] != expiry:
            nb_pdr_invalid[e, src] = wp.uint8(1)
        elif prior == seq:
            nb_pdr_seq[e, src, bucket] = -seq
            wp.atomic_add(nb_pdr_gcs_received, e, 1)
