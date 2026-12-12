"""Do not mislabel Zhang discovery credit as GCS packet delivery or RF airtime."""
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288


def test_zhang_discovery_not_recorded_as_gcs_delivery_or_radio_airtime():
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    b=w.buffers;n=w.network.data
    before=b['reward_components'].numpy()[0].copy()
    r0=float(b['reward'].numpy()[0])
    # In Xue-C3, the Zhang discovery is proven by ground truth plus DS
    # delivered to GCS, not by local-only evidence at the UAV.
    wp.to_torch(b['truth'])[0,75]=1
    wp.to_torch(n['ledger_pos'])[0,6,0,75]=3
    wp.to_torch(n['ledger_gen'])[0,6,0,75]=3
    apply_zhang_reward_v288(w)
    components=b['reward_components'].numpy()[0]
    r2=float(b['v288_discovery_bonus'].numpy()[0])
    assert r2==10.
    np.testing.assert_allclose(components[1],before[1],atol=1e-6)
    np.testing.assert_allclose(components[6],before[6],atol=1e-6)
    np.testing.assert_allclose(components.sum()-before.sum(),float(b['reward'].numpy()[0])-r0,atol=1e-4)
