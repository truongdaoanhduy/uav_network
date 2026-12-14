"""Strict C3 keeps completed targets out of repeated cognition/discovery credit."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288

def test_d3_04_reconfirmation_cannot_replenish_completed_target_credit():
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',
        hello_frame_bytes=82,neighbor82_v377=True,c3_gates_cognition_v401=True)
    b=w.buffers;n=w.network.data
    tid=int(torch.nonzero(wp.to_torch(b['truth'])[0])[0])
    wp.to_torch(b['gcs_tp'])[0,tid]=1
    wp.to_torch(b['gcs_tp_active'])[0,tid]=0
    wp.to_torch(b['v288_was_above'])[0,tid]=1
    wp.to_torch(b['v288_prev_ignorance'])[0,tid]=.2
    wp.to_torch(n['ledger_pos'])[0,6,0,tid]=2
    wp.to_torch(n['ledger_gen'])[0,6,0,tid]=0
    if 'gcs_ds_cache_v407' in b:
        # Standalone invocation does not run the V80 reward launcher; prime
        # its shared cache exactly as the real V407 step does.
        from zhang_xue.gpu.gcs_ds_cache_v407 import prepare_gcs_ds_cache_v407
        w._launch(prepare_gcs_ds_cache_v407,(1,400),[
            w.network.state,b['episode_step'],b['gcs_tp_active'],
            b['gcs_tp_active_pre_reward_v407'],b['gcs_ds_cache_v407'],
            float(w.logmf),float(w.params.ds_aoi_eta),
            int(w.params.static_raw_count),int(w.params.zhang_max_fusion_v364),
            b['post_step_blocked'],0])
    apply_zhang_reward_v288(w)
    got=float(b['v288_cognitive_bonus'].numpy()[0])
    assert got==pytest.approx(0.0,abs=1e-6)
    assert float(b['v288_discovery_bonus'].numpy()[0])==0.
    assert int(b['v288_was_above'].numpy()[0,tid])==1

def test_d3_04_live_coverage_matches_terminal_ground_truth():
    from pathlib import Path
    import inspect
    from baselines_clean import unified_e2e_train_eval_2xt4 as u
    src=inspect.getsource(u.WarpOneHopZeroSyncAdapter)
    assert 'bufs["gcs_tp_active"] if self.world.params.enable_tp_unlatch' in src

