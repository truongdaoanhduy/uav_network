"""V410-D1-02 scientific runtime contract must follow reseeded world checkpoint."""
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


def test_reseeded_adapter_checkpoint_can_resume_on_matching_new_seed():
    original = WarpOneHopZeroSyncAdapter(num_envs=1,device="cpu",seed=44,horizon=12)
    original.reset(seed=99)
    state = original.state_dict()
    assert state["effective_runtime_overrides_v405"]["seed"] == 99
    restored = WarpOneHopZeroSyncAdapter(num_envs=1,device="cpu",seed=99,horizon=12)
    restored.load_state_dict(state)
