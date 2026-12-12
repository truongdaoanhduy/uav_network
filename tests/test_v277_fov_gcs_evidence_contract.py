"""V277: sensor cannot infer distant truth; a silent network cannot certify targets at GCS."""
from pathlib import Path

import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

CFG = (Path(__file__).resolve().parents[1] /
       'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml')


def test_distant_truth_not_visible_and_gcs_cannot_confirm_without_data_packets():
    params = GPUWorldV80Params.from_yaml(CFG, envs=1, device='cpu', seed=44)
    assert params.fov_radius_m == 50.0
    assert (params.pd, params.pf, params.confirm_th) == (0.9, 0.1, 0.9)
    world = WarpParallelMissionV80(params)
    w = world.buffers
    net = world.network.data
    # A faraway target in the opposite corner cannot be sensed from the
    # prescribed launch quarter-disk around GCS. This is test truth ONLY.
    far_cell = 399
    truth = w['truth'].numpy()
    truth[0, far_cell] = 1
    wp.copy(w['truth'], wp.array(truth, dtype=wp.uint8, device='cpu'))
    for _ in range(2):
        # The action selects NO_SEND for every UAV. Only HELLO/control packets may run.
        world.step(
            wp.zeros((1,6,2),dtype=wp.float32,device='cpu'),
            wp.zeros((1,6),dtype=wp.int32,device='cpu'),
        )
    generations = net['ledger_gen'].numpy()
    assert np.all(generations[0, :, :, far_cell] == -1), 'Unseen target leaked into local DS ledgers'
    assert np.any(generations[0, :6, :6, :] >= 0), 'Control test never sensed any cells'
    assert np.all(generations[0, 6, :, :] == -1), 'GCS should have no data if UAVs chose NO_SEND'
    assert not np.any(w['gcs_tp'].numpy()), 'GCS confirmed target without delivered evidence'
    assert not np.any(w['gcs_fp'].numpy()), 'GCS declared false targets without delivered evidence'
    # Source [truth] is never included in raw observations: farthest pooled T remains zero.
    obs = w['obs'].numpy()
    assert np.all(obs[0, :, 14+99] == 0.0)
    assert np.all(obs[0, :, 214+99] == 1.0)
