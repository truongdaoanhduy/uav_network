"""New fullflow run must request all original TRAIN/EVAL telemetry streams."""
from pathlib import Path

from scripts.gpu.v176_deferred_launch import parse_args,plan


def test_v191_train20k_fullflow_plan_logging_contract(tmp_path):
    args=parse_args(['--algorithm','matd3','--runs-dir',str(tmp_path),'--offline-ok'])
    assert args.episode_observability
    plan_data=plan(args,'matd3',tmp_path/'newrun','v191test')
    cmd=plan_data['training_command']
    assert '--episode-raw-logging' in cmd
    assert '--forensic-optimizer-log' in cmd
    assert '--forensic-reward-log' in cmd
    assert cmd[cmd.index('--episode-window-sizes')+1]=='32,64,128'
    assert cmd[cmd.index('--deferred-actor-every-vector-steps')+1]=='100'
    assert plan_data['raw_first_observability'] is True
    assert set(('episodes','reward','optimizer','validation','test','progress'))<=set(plan_data['raw_first_streams'])
    assert plan_data['post_training']['validation_episodes_per_checkpoint']==100
    assert plan_data['post_training']['test_episodes_best_only']==1000


def test_v191_no_extra_learning_actions_when_opted_out(tmp_path):
    args=parse_args(['--algorithm','matd3','--runs-dir',str(tmp_path),'--offline-ok',
                     '--no-episode-observability'])
    info=plan(args,'matd3',tmp_path/'disabled','v191noep')
    assert '--episode-raw-logging' not in info['training_command']
    assert info['raw_first_observability'] is False
