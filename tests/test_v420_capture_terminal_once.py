import torch
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter
from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe
from baselines_clean.v419_fig10_capture import _capture_fig10_pre_reset_v419,_capture_gcs_network_pre_reset_v419
from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics
from baselines_clean.terminal_ds_diagnostics_v420 import capture_ds_gap_v420


def test_empty_window_keeps_progress_axes_and_network_schema(tmp_path):
    tracker=TrainingFig10Metrics(envs=1,device=torch.device('cpu'),log_interval=2,
        output_dir=tmp_path,seed=44)
    row=tracker.flush(0)
    assert row['train_outer_step_end']==0 and row['cumulative_completed_episodes']==0
    assert row['valid_delivered_data']==0 and row['invalid_cohort_episodes']==0
    assert row['mean_collision_uav_step_events'] is None


def test_evaluation_capture_masks_worlds_that_already_had_their_first_terminal_snapshot():
    env=WarpOneHopZeroSyncAdapter(1,device='cpu',seed=44,horizon=1)
    env.reset(seed=44);probe=V419EvalProbe(env);masks=[];ds_masks=[];launch=env.world._launch
    def observe(kernel,*args,**kw):
        if kernel is capture_ds_gap_v420:ds_masks.append(args[1][1].numpy().copy())
        if kernel in (_capture_fig10_pre_reset_v419,_capture_gcs_network_pre_reset_v419):
            masks.append(args[1][1].numpy().copy())
        return launch(kernel,*args,**kw)
    env.world._launch=observe
    try:
        for _ in range(2):
            env.step(torch.zeros(1,6,5),torch.zeros(1,6,dtype=torch.uint8),auto_reset=False)
        result=probe.result()
    finally:probe.close()
    assert [x.tolist() for x in masks]==[[1],[1],[0],[0]]
    assert result['completed_episodes']==1
    assert [x.tolist() for x in ds_masks]==[[1],[0]]
