"""V392 per-physical ACK TX energy when main/sidecar frame spans MAC slices."""
from zhang_xue.gpu.state_v67 import HAS_WARP
if HAS_WARP:
    from zhang_xue.gpu.state_v67 import (
        HAS_WARP, wp, NetworkBuffersV67, SimDimsV67, ST_TX_ACK, ST_TX, PKT_E2E_ACK,
        SOURCE_PHY_ACK_CAP, NEVER_US, TX_MAC_ACK_US,
    )

    @wp.func
    def apply_ack_carry_energy_v392(s:NetworkBuffersV67,dims:SimDimsV67,
            e:int,r:int,carry_us:int,tx_p:float,sign:float):
        """Cancel prior carry or add next carry using actual latched ACK power.

        Preserves the original relative RF energy tally, including each source
        ACK sidecar that is overlapping a regular MAC main frame.
        """
        if s.radio_alive[e,r]==wp.uint8(0):
            return
        if dims.ack_power_control_v392 != 0:
            is_ack_main=int(s.state[e,r]) == ST_TX_ACK
            if int(s.state[e,r]) == ST_TX and int(s.next_hop[e,r]) >= 0:
                slot_ack=int(s.active_slot[e,r])
                if slot_ack >= 0 and int(s.q_type[e,r,slot_ack]) == PKT_E2E_ACK:
                    is_ack_main=True
            if is_ack_main:
                s.ack_extra_energy_j_v392[e,r] += sign*(
                    s.frame_tx_power[e,r]-tx_p)*(dims.pa_slope * 1.0e-6)*float(carry_us)
            if dims.route_mode == 2:
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    ack_idx=r+ack_k*dims.n_radio
                    ack_end=s.direct_ack_end[e,ack_idx]
                    if ack_end != NEVER_US:
                        ack_carry=wp.clamp(s.now[e]-(ack_end-TX_MAC_ACK_US),0,TX_MAC_ACK_US)
                        s.ack_extra_energy_j_v392[e,r] += sign*(
                            s.direct_ack_power_v392[e,ack_idx]-tx_p)*(dims.pa_slope * 1.0e-6)*float(ack_carry)
