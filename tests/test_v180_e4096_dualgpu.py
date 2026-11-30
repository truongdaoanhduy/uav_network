"""V180 E4096/B8192 dual-device launch contracts (no billable CUDA run)."""
from pathlib import Path
import json
import pytest
from scripts.gpu import v176_deferred_launch as launch
from scripts.gpu import v176_tracking as tracking
from scripts.gpu import v173_canonical_baseline_launch as canonical
from scripts.gpu.v176_actor_bank import ActorBank, atomic_manifest, read_manifest, digest


def test_v180_default_budget_and_split_devices(tmp_path):
    args=launch.parse_args(['--algorithm','matd3','--offline-ok','--runs-dir',str(tmp_path),
                            '--world-device','cuda:0','--learner-device','cuda:1'])
    assert (args.envs,args.batch_size,args.replay_capacity)==(4096,8192,1000000)
    p=launch.plan(args,'matd3',tmp_path/'run','v180check')
    cmd=p['training_command']
    assert cmd[cmd.index('--envs')+1]=='4096'
    assert cmd[cmd.index('--batch-size')+1]=='8192'
    assert cmd[cmd.index('--world-device')+1]=='cuda:0'
    assert cmd[cmd.index('--learner-device')+1]=='cuda:1'
    assert p['envs']==4096 and p['batch_size']==8192
    assert p['replay_device']=='cpu'
    assert p['post_training_command'][-4:]==['--world-device','cuda:0','--learner-device','cuda:1']
    tr=tracking.parse_args(p['tracking_command'][2:])
    assert (tr.envs,tr.batch_size)==(4096,8192)


def test_legacy_v173_budget_preserved_and_invalid_partial_change_rejected():
    old=canonical.parse_args(['--offline-ok'])
    assert (old.envs,old.batch_size)==(1024,2048)
    assert canonical.preflight(old) is None
    for flags in (['--envs','4096'],['--batch-size','8192'],
                  ['--envs','0','--batch-size','8192']):
        with pytest.raises((ValueError,SystemExit,RuntimeError)):
            a=canonical.parse_args(['--offline-ok',*flags])
            canonical.preflight(a)


def test_actor_bank_transition_count_env_aware_and_tamper_rejected(tmp_path):
    bank=ActorBank(tmp_path/'actors','matd3',100,envs=4096)
    assert bank.manifest['envs']==4096
    rows=[]
    for step in (0,100):
        f=bank.root/f'actor_step{step:08d}.pt'
        f.write_bytes(b'placeholder-not-a-real-model'+bytes([step//100]))
        rows.append({
            'file':f.name,'sha256':digest(f),'bytes':f.stat().st_size,
            'kind':'actor_only','vector_step':step,
            'true_transitions':step*4096,'final':step==100
        })
    bank.manifest.update(complete=True,final_step=100,snapshots=rows)
    atomic_manifest(bank.root,bank.manifest)
    assert read_manifest(bank.root)['envs']==4096
    bank.manifest['snapshots'][1]['true_transitions']=100*1024
    atomic_manifest(bank.root,bank.manifest)
    with pytest.raises(ValueError,match='metadata'):
        read_manifest(bank.root)
    bank.manifest['snapshots'][1]['true_transitions']=100*4096
    bank.manifest['envs']=0
    atomic_manifest(bank.root,bank.manifest)
    with pytest.raises(ValueError,match='environment count'):
        read_manifest(bank.root)


def test_v180_preflight_requires_valid_devices_and_budget():
    args=launch.parse_args(['--offline-ok','--algorithm','matd3','--world-device','cuda:0','--learner-device','cuda:1'])
    assert canonical.preflight(args) is None
    assert all(canonical.frozen_pin_checks().values())


def test_v180_kaggle_notebook_exports_only_notebook_and_validates_two_gpu(tmp_path):
    from scripts.maintenance.export_v180_kaggle_notebook import export
    path=export(tmp_path/'v180.ipynb')
    nb=json.loads(path.read_text())
    source='\n'.join(''.join(c['source']) for c in nb['cells'])
    for phrase in ('experiment/v180-e4096-b8192-kaggle-dualt4-20261130',
                   'GPU_LAYOUT = "split"', 'torch.cuda.device_count()',
                   'Cross-device transfer smoke: PASS',
                   '--world-device','--learner-device','replay_preflight',
                   'sys.path[:0]'):
        assert phrase in source,phrase
    assert 'RUN_FULL_FLOW = False' in source
    assert 'RUN_FULL_FLOW = True' not in source
    for c in nb['cells']:
        if c['cell_type']=='code':
            compile(''.join(c['source']),str(path),'exec')


def test_v180_post_recovery_budget_mismatch_blocks_before_side_effects(tmp_path):
    from scripts.gpu.v179_post_recovery import recover
    args=launch.parse_args(['--algorithm','matd3','--offline-ok','--execute',
                            '--resume-post-training',str(tmp_path)])
    folder=tmp_path
    (folder/'result.json').write_text(json.dumps({
        'status':'V84_ROLLOUT_COMPLETED', 'algorithm':'matd3',
        'seed':44, 'train_episode_target':20000,
        'training_episodes_completed':20000,
        'deferred_actor_snapshots_complete':True}))
    (folder/'execution_plan.json').write_text(json.dumps({
        'algorithm':'matd3','seed':44,'output_dir':str(folder),
        'scenario_sha256':canonical.SCENARIO_SHA,
        'envs':1024,'batch_size':2048}))
    with pytest.raises(ValueError,match='incompatible'):
        recover(args,launch)
    assert not (folder/'complete.marker').exists()
    assert not (folder/'recovery.tracking.log').exists()


def test_v180_direct_launcher_dry_run_without_pythonpath(tmp_path):
    import subprocess,sys,os
    root=Path(__file__).resolve().parents[1]
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    cmd=[sys.executable,str(root/'scripts/gpu/v176_deferred_launch.py'),
         '--offline-ok','--algorithm','matd3','--runs-dir',str(tmp_path/'uncreated'),
         '--world-device','cuda:0','--learner-device','cuda:1']
    child=subprocess.run(cmd,cwd=root,env=env,text=True,capture_output=True,timeout=30)
    assert child.returncode==0,child.stderr
    output=json.loads(child.stdout)
    assert (output['envs'],output['batch_size'])==(4096,8192)
    assert not (tmp_path/'uncreated').exists()
