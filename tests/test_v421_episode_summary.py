"""Episode distributions survive Train/Val aggregation and plot export."""
import pytest


def rows():
    from tests.test_v419_wandb_three_sections import _case
    result=[_case(0,tp=0),_case(1,tp=15)]
    for row,ret,length in zip(result,[10.,30.],[2,6]):
        row.update(episode_return=ret,episode_length=length)
    return result


def test_eval_reports_episode_length_return_distribution_and_full15_rate():
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    got=summarize_episode_rows(rows())
    assert got['mean_episode_length']==4.
    assert got['std_episode_return']==10.
    assert got['episode_return_p25']==15.
    assert got['episode_return_median']==20.
    assert got['episode_return_p75']==25.
    assert got['full15_success_rate']==.5


def test_eval_plot_keeps_new_per_episode_units():
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    from baselines_clean.v419_wandb_three_sections import evaluation_points
    got=evaluation_points([dict(vector_step=150,metrics=summarize_episode_rows(rows()))])[0]
    assert got['Evaluation/episode_length']==4.
    assert got['Evaluation/episode_return_std']==10.
    assert got['Evaluation/full15_success_rate']==.5


def test_train_window_and_plot_report_only_completed_episode_distribution(tmp_path):
    import torch
    from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics
    from baselines_clean.v419_wandb_three_sections import training_point
    m=TrainingFig10Metrics(output_dir=tmp_path,envs=2,device=torch.device('cpu'),seed=44,log_interval=2)
    # Public observe() is driven below as a real terminal capture.
    info=dict(collision_uav_events=torch.zeros(2),oob_uav_events=torch.zeros(2))
    m.observe(step=1,reward=torch.tensor([10.,7.]),done=torch.tensor([True,False]),
        gcs_tp=torch.tensor([15.,0.]),gcs_u=torch.zeros(2),info=info)
    m.observe(step=2,reward=torch.tensor([5.,3.]),done=torch.tensor([False,True]),
        gcs_tp=torch.tensor([0.,0.]),gcs_u=torch.zeros(2),info=info)
    got=m.flush(2)
    assert got['mean_episode_length']==1.5
    assert got['full15_success_rate']==.5
    assert got['std_episode_return']==0.
    point=training_point(got,step=2)
    assert point['Training/episode_length']==1.5
    assert point['Training/full15_success_rate']==.5
