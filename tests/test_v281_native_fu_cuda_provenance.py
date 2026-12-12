"""V281 Warp-native Zhang-local55 DS provenance regression, including CUDA stream."""
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
import warp as wp

from zhang_xue.belief.dempster_shafer import fuse_raw_provenance_counts
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280

SCENARIO = (Path(__file__).resolve().parents[1] /
            'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml')


@pytest.mark.parametrize('device,nondefault_stream', [
    ('cpu',False), ('cuda:0',False), ('cuda:0',True),
])
def test_native_20x20_fu_has_no_neighbor_or_gcs_oracle_and_matches_cpu_math(device,nondefault_stream):
    wp.init()
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if device.startswith('cuda'):
        stream = torch.cuda.Stream(device=device) if nondefault_stream else torch.cuda.current_stream(device)
        torch_ctx = torch.cuda.stream(stream)
        warp_ctx = wp.ScopedStream(wp.stream_from_torch(stream))
    else:
        torch_ctx = nullcontext()
        warp_ctx = nullcontext()

    with torch_ctx, warp_ctx:
        p = GPUWorldV80Params.from_yaml(SCENARIO, envs=1, device=device, seed=44)
        w = WarpParallelMissionV80(p)
        pos = wp.to_torch(w.buffers['positions'])
        px = int(pos[0,0,0].item() // 50)
        py = int(pos[0,0,1].item() // 50)
        cid = py*20+px
        neighbor = py*20+(px^1)
        pos_counts = wp.to_torch(w.network.state.ledger_pos)
        neg_counts = wp.to_torch(w.network.state.ledger_neg)
        generation = wp.to_torch(w.network.state.ledger_gen)

        def local_values():
            return local_ds_from_world_v280(w,learner_device=device)[0,0].cpu().tolist()

        assert local_values() == pytest.approx([0.0,1.0])
        pos_counts[0,0,0,neighbor]=3
        generation[0,0,0,neighbor]=0
        assert local_values() == pytest.approx([0.0,1.0])  # no pooling
        pos_counts[0,6,0,cid]=6
        generation[0,6,0,cid]=0
        assert local_values() == pytest.approx([0.0,1.0])  # no GCS oracle

        pos_counts[0,0,0,cid]=2
        neg_counts[0,0,0,cid]=1
        generation[0,0,0,cid]=0
        result=local_values()
        exact=fuse_raw_provenance_counts(
            pos_counts[0,0,:,cid].cpu().numpy(),
            neg_counts[0,0,:,cid].cpu().numpy(),
            generation[0,0,:,cid].cpu().numpy(),
            mf=p.ds_mf,me=p.ds_me,mode='sum',
        )
        assert result == pytest.approx([exact[0],exact[2]],abs=1e-5)
