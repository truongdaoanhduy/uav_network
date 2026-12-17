"""Plot phases use a shared training-transition axis, independent of wall time."""
from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb
from tests.test_v419_wandb_three_sections import _Wandb


def test_train_and_validation_at_same_checkpoint_share_env_step(tmp_path):
    fake=_Wandb()
    w=ThreeSectionWandb(tmp_path,project='test',entity=None,algo='matd3',seed=44,
        wandb_module=fake,config={'num_envs':1024})
    w.emit_training({'Training/vector_step':150,'Training/episode_return':3.})
    w.emit_evaluation([{'Evaluation/vector_step':150,'Evaluation/episode_return':5.}])
    assert [p['env_step'] for p in fake.runs[0].rows]==[153600,153600]
    axes={args[0]:options['step_metric'] for args,options in fake.runs[0].metrics if args[0].endswith('/*')}
    assert set(axes.values())=={'env_step'}
    w.close()
