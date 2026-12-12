"""G06 closure test: direct source DSDV vs Warp and exact 1..6-hop traces.

Use the *unchanged* UavNetSim SimPy source in tests/test_v315... and the
isolated DSDV routing-table code, not a hand-written mathematical imitation.
"""
from tests.test_v355_g06_dsdv_oracle import (  # noqa: F401
    test_original_dsdv_update_matches_warp_seq_metric_and_next_hop,
    test_dsdv_expiry_strictly_after_deadline_matches_original,
)
from tests.test_v315_dsdv_event_parity import (  # noqa: F401
    test_real_simpy_dsdv_generated_packet_timeline_vs_warp_no_rf_reception,
    test_real_source_immediate_duplicate_id_forwarded_once_like_warp,
    test_upstream_independent_purge_triggers_hello_without_periodic_due,
)
from tests.test_v316_source_multi_hop_packet_traces import (  # noqa: F401
    test_controlled_original_simpy_mac_transmit_trace_exact_1_to_6_hops,
)
