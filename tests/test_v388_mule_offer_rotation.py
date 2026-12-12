"""Equal-freshness ordering depends on the radio, not the global packet ID."""
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67


def _selection(sequence, arrival):
    n = WarpCompressedRadioNetworkV67(1, num_uavs=6, grid_w=20, q_cap=8,
        k_entries=16, device='cpu', routing_profile='neighbor82',
        neighbor82_v377=True, enable_peer=True, enable_peer_telemetry=True)
    s = n.data
    gen = s['ledger_gen'].numpy()
    gen[0, 0, 0, :120] = 1
    s['ledger_gen'].assign(gen)
    s['now'].zero_()
    s['next_seq'].fill_(sequence)
    local = s['tx_arrival_next'].numpy()
    local[0, 0] = arrival
    s['tx_arrival_next'].assign(local)
    dst = np.full((1, 6), -1, np.int32)
    dst[0, 0] = 6
    wp.launch(inject_v67, (1, 6), inputs=[n.state, n.dims,
        wp.array(dst, dtype=wp.int32, device='cpu')], device='cpu')
    q = s['q_word0'].numpy()[0, 0, 0, :16]
    assert s['q_entries'].numpy()[0, 0, 0] == 16
    assert s['q_seq'].numpy()[0, 0, 0] == sequence
    return [(int(x) >> 3) & 511 for x in q]


def test_local_admissions_at_same_clock_rotate_equal_generation_ties():
    first, later = _selection(1, 1), _selection(1, 17)
    assert first != later
    assert all(0 <= x < 120 for row in (first, later) for x in row)


def test_other_radios_sequence_does_not_change_this_radios_ties():
    assert _selection(1, 1) == _selection(17, 1)
