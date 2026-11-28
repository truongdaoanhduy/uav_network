"""Phase 2 preflight: canonical launcher must preserve checkpoint and progress observability."""
import argparse
import importlib.util
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('canonical_wrapper',ROOT/'scripts/gpu/run_v115_canonical_ds_baseline.py')
wrapper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)

@pytest.mark.parametrize('algorithm',('matd3','masac'))
def test_launcher_forwards_checkpoint_and_instrumentation(algorithm,tmp_path):
    ckpt=tmp_path / (algorithm+'_ckpt.pt')
    args=argparse.Namespace(
        allow_experimental_physics=True,
        scenario=wrapper.DEFAULT_SCENARIO,learner_config=wrapper.DEFAULT_LEARNER_CFG,
        algorithm=algorithm,envs=64,steps=96,batch_size=256,replay_capacity=8192,
        world_device='cuda:0',learner_device='cuda:0',seed=44,eval_episodes=2,
        eval_seed=10844,output=tmp_path/'out.json',save_checkpoint=ckpt,
        log_interval=24,updates_per_step=1,learning_starts=4096
    )
    c=wrapper.build_command(args)
    for opt,value in [('--save-checkpoint',str(ckpt)),('--log-interval','24'),('--eval-seed','10844'),
                      ('--updates-per-step','1'),('--learning-starts','4096')]:
        assert opt in c,(opt,c)
        assert c[c.index(opt)+1]==value,(opt,c)
    assert c[c.index('--baseline-mode')+1]=='canonical_continuous'
    assert c[c.index('--replay-action-mode')+1]=='raw'
    assert c[c.index('--algorithm')+1]==algorithm

def test_launcher_no_checkpoint_by_default(tmp_path):
    a=argparse.Namespace(allow_experimental_physics=True,scenario=wrapper.DEFAULT_SCENARIO,
        learner_config=wrapper.DEFAULT_LEARNER_CFG,algorithm='matd3',envs=64,steps=64,batch_size=256,
        replay_capacity=8192,world_device='cuda:0',learner_device='cuda:0',seed=44,eval_episodes=0,
        eval_seed=10044,output=tmp_path/'out.json',save_checkpoint=None,log_interval=16,
        updates_per_step=1,learning_starts=4096)
    c=wrapper.build_command(a)
    assert '--save-checkpoint' not in c
