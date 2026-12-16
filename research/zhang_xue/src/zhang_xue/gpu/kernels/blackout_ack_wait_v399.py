"""Release interrupted MAC ACK waits without changing queued DATA attempts."""
from zhang_xue.gpu.state_v67 import (HAS_WARP, wp, NetworkBuffersV67, ST_WAIT_ACK,
    ST_IDLE, ST_TX, ST_TX_ACK, NEVER_US, SimDimsV67, PKT_DATA, PKT_E2E_ACK)

if HAS_WARP:
    from zhang_xue.gpu.network_view_v411_abort_main_tx_on_blackout_v408 import NV411_abort_main_tx_on_blackout_v408_0,NV411_abort_main_tx_on_blackout_v408_1
    @wp.func
    def suspend_ack_wait_v399(nb_active_slot: wp.array2d(dtype=wp.int16),nb_deadline: wp.array2d(dtype=wp.int32),nb_next_hop: wp.array2d(dtype=wp.int8),nb_q_used: wp.array3d(dtype=wp.uint8),nb_retries: wp.array2d(dtype=wp.uint8),nb_state: wp.array2d(dtype=wp.int8),nb_tx_pkt_id: wp.array2d(dtype=wp.int32),nb_wait_ack_deadline: wp.array2d(dtype=wp.int32),nb_wait_ack_nh: wp.array2d(dtype=wp.int8),nb_wait_ack_pid: wp.array2d(dtype=wp.int32),dims:SimDimsV67,e:int,r:int):
        if int(nb_state[e,r])==ST_WAIT_ACK or nb_wait_ack_deadline[e,r]!=NEVER_US:
            if int(nb_state[e,r])==ST_WAIT_ACK:
                nb_state[e,r]=wp.int8(ST_IDLE)
                nb_deadline[e,r]=NEVER_US
            nb_wait_ack_deadline[e,r]=NEVER_US
            nb_wait_ack_pid[e,r]=-1
            nb_wait_ack_nh[e,r]=wp.int8(-1)
            nb_tx_pkt_id[e,r]=-1
            nb_next_hop[e,r]=wp.int8(-1)
            # An interrupted ACK is not a successful retry. Preserve CW and
            # ownership for DATA and E2E_ACK if the same FIFO slot still exists.
            slot=int(nb_active_slot[e,r])
            if slot<0 or slot>=dims.q_cap or nb_q_used[e,r,slot]==wp.uint8(0):
                nb_active_slot[e,r]=wp.int16(-1)
                nb_retries[e,r]=wp.uint8(0)
            # Backoff/frozen belong to the MAC, not the ACK-wait handler.

if HAS_WARP:
    from .mac_storage_v383 import _source_attempt_bucket_v318

    @wp.func
    def abort_main_tx_on_blackout_v408(nv_0: NV411_abort_main_tx_on_blackout_v408_0,nv_1: NV411_abort_main_tx_on_blackout_v408_1,dims:SimDimsV67,
                                       e:int,r:int):
        # Xue blackout suspends an interrupted RF attempt: a prefix is not a
        # completed MAC transmission. Retain its FIFO owner/CW so HELLO cannot
        # overtake an interrupted retry when this radio leaves blackout.
        st=int(nv_1.state[e,r])
        if st==ST_TX:
            phys=int(nv_0.active_slot[e,r])
            if (int(nv_0.next_hop[e,r])>=0 and phys>=0 and phys<dims.q_cap
                    and nv_0.q_used[e,r,phys]!=wp.uint8(0)):
                typ=int(nv_0.q_type[e,r,phys])
                if typ==PKT_DATA or typ==PKT_E2E_ACK:
                    old=int(nv_0.q_upstream_ttl[e,r,phys])
                    if old>0:
                        nv_0.q_upstream_ttl[e,r,phys]=wp.uint16(old-1)
                    if typ==PKT_DATA and dims.route_mode==2:
                        org=int(nv_0.q_src[e,r,phys])
                        seq=int(nv_0.q_seq[e,r,phys])
                        if org>=0 and org<dims.n_radio and seq>0:
                            b=_source_attempt_bucket_v318(nv_1.source_attempt_expiry,nv_1.source_attempt_key,e,r,org,seq,nv_0.now[e])
                            if b>=0 and nv_1.source_attempt_key[e,r,org,b]==seq:
                                count=int(nv_0.source_attempt_count[e,r,org,b])
                                if count>0:
                                    nv_0.source_attempt_count[e,r,org,b]=wp.uint8(count-1)
        if st==ST_TX_ACK:
            nv_0.ack_dst[e,r]=wp.int8(-1)
            nv_0.ack_pid[e,r]=-1
        nv_1.state[e,r]=wp.int8(ST_IDLE)
        nv_0.deadline[e,r]=NEVER_US
        # ST_TX_ACK borrows the radio without owning the queued DATA. Its
        # cancellation must preserve that DATA's contention state as well.
        if st==ST_TX:
            slot=int(nv_0.active_slot[e,r])
            if slot<0 or slot>=dims.q_cap or nv_0.q_used[e,r,slot]==wp.uint8(0):
                nv_0.active_slot[e,r]=wp.int16(-1)
                nv_0.retries[e,r]=wp.uint8(0)
                nv_0.frozen[e,r]=wp.uint8(0)
                nv_0.backoff_rem[e,r]=0
        nv_0.next_hop[e,r]=wp.int8(-1)
        nv_1.tx_pkt_id[e,r]=-1
