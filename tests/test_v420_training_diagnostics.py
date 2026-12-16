import json
from types import SimpleNamespace
import torch
from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook
from scripts.v419_wandb_three_sections import local_phase_data


def test_local_metrics_survive_offline_and_rebuild(tmp_path):
    args=SimpleNamespace(wandb_online=False,checkpoint_dir=tmp_path,algo='matd3')
    h=V419WandbTrainingHook(args,seed=44,start_step=0,device=torch.device('cpu'))
    h.update({'critic_loss':torch.tensor(2.),'actor_loss':torch.tensor(0.),
              'actor_updated':False,'q1_mean':1.25})
    h.update({'critic_loss':torch.tensor(4.),'actor_loss':torch.tensor(8.),
              'actor_updated':True,'q1_mean':2.75})
    diag=h.finish_window(torch.stack(h.extra_tensors()).tolist())
    assert diag['critic_loss']==3.
    assert diag['actor_loss']==8.
    assert diag['q1_mean']==2.
    h.publish_training({},step=10,critic=3.,actor=8.,reward=1.,sps=20.,updates=2,diagnostics=diag)
    saved=local_phase_data(tmp_path,phase='training')['training'][0]
    assert saved['Training/actor_loss']==8.
    assert saved['Training/q1_mean']==2.
    assert saved['Training/critic_loss']==3.
    # Rollback discards future local metrics before rebuilding any remote run.
    V419WandbTrainingHook(args,seed=44,start_step=5,device=torch.device('cpu'))
    assert not (tmp_path/'training_diagnostics.jsonl').exists()


def test_warmup_has_no_fabricated_loss(tmp_path):
    h=V419WandbTrainingHook(SimpleNamespace(wandb_online=False,checkpoint_dir=tmp_path),
                           seed=44,start_step=0,device=torch.device('cpu'))
    diag=h.finish_window(torch.stack(h.extra_tensors()).tolist())
    assert 'actor_loss' not in diag and 'critic_loss' not in diag
    h.publish_training({},step=2,critic=None,actor=None,reward=1.,sps=20.,updates=0,diagnostics=diag)
    point=json.loads((tmp_path/'training_diagnostics.jsonl').read_text())['point']
    assert 'Training/actor_loss' not in point and 'Training/critic_loss' not in point
