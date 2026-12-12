"""GCS credit equals bounded DS uncertainty improvement, not raw packet counts."""
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387


def test_one_hovered_cell_has_finite_information_credit_and_gcs_gate():
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    assert w.params.network_information_gain_reward_v387
    s=w.network.data;pos=wp.to_torch(s['ledger_pos']);gen=wp.to_torch(s['ledger_gen'])
    # Local sensor samples alone must not reward GCS delivery if no packet.
    pos[0,0,0,68]=10;gen[0,0,0,68]=10
    assert float(gcs_information_gain_v387(w)[0])==0.0
    pos[0,6,0,68]=3;gen[0,6,0,68]=3
    wp.to_torch(w.buffers['episode_step'])[0]+=1  # next network tick
    first=float(gcs_information_gain_v387(w)[0])
    assert .99<first<1.0
    second=float(gcs_information_gain_v387(w)[0])
    # D5: a reward event is consumptive once per tick; do not expose the
    # same positive delta again to an extra composer call (reward farming).
    assert second==0.0  # repeated read is reward-once idempotent
    for count in range(4,100):
        pos[0,6,0,68]=count
        wp.to_torch(w.buffers['episode_step'])[0]+=1
        gain=float(gcs_information_gain_v387(w)[0])
        assert gain>=-1e-7
    # Bounded by initial Shannon/DS ignorance in [0,1] per cell.
    assert float(w.buffers['gcs_min_u_v387'].numpy()[0,68])>=0
    assert float(w.buffers['gcs_min_u_v387'].numpy()[0,68])<1e-5
    assert first<1.1  # cached second read is not a second reward paid by runner
    w.reset(np.array([1],dtype=np.uint8))
    assert float(w.buffers['gcs_min_u_v387'].numpy()[0,68])==1.0


def test_peer_gossip_untouched_gcs_cannot_create_gcs_information_gain():
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    s=w.network.data;pos=wp.to_torch(s['ledger_pos']);gen=wp.to_torch(s['ledger_gen'])
    for u in range(6):
        pos[0,u,0,54]=20;gen[0,u,0,54]=10
    assert float(gcs_information_gain_v387(w)[0])==0.0
