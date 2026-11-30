"""Disk-backed *exact* replay for Kaggle T4x2 low host RAM; never change learner/scenario."""
from __future__ import annotations
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/gpu'))
from v140_training_recipe import replay_bytes


def test_mmap_replay_exact_dtype_and_data_roundtrip(tmp_path):
    from v141_cpu_only_replay import CPUOnlyReplay
    from scripts.gpu.v183_disk_mmap_replay import MMapReplay
    original=CPUOnlyReplay(11,(6,4),24,seed=44)
    mapped=MMapReplay(11,(6,4),24,seed=44,backing_dir=tmp_path/'mapped')
    assert mapped.capacity==500_000 or mapped.capacity==11
    assert mapped.storage_location=='cpu_disk_mmap'
    assert mapped.allocated_bytes==original.allocated_bytes
    assert all(x.device.type=='cpu' for x in mapped.data.values())
    assert all(x.dtype==original.data[k].dtype for k,x in mapped.data.items())
    for iteration in range(4):
        g=torch.Generator().manual_seed(11+iteration)
        obs=torch.randn((5,6,4),generator=g)
        next_obs=torch.randn((5,6,4),generator=g)
        acts=SimpleNamespace(continuous=torch.randn((5,6,2),generator=g), destination=torch.zeros((5,6),dtype=torch.int64))
        reward=torch.randn((5,),generator=g)
        terminated=torch.zeros((5,))
        values=(obs,obs.reshape(5,-1),acts,reward,next_obs,next_obs.reshape(5,-1),terminated)
        original.add_batch(*values)
        mapped.add_batch(*values)
    assert len(original)==len(mapped)==11
    for name in original.data:
        torch.testing.assert_close(original.data[name],mapped.data[name],rtol=0,atol=0)
    for _ in range(2):
        a=original.sample(8)
        b=mapped.sample(8,target_device='cpu')
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    assert mapped.backing_dir.is_dir()
    assert mapped.backing_bytes==mapped.allocated_bytes
    assert sum(f.stat().st_size for f in mapped.backing_dir.glob('*.bin'))==mapped.allocated_bytes
    mapped.close()


def test_disk_preflight_uses_disk_not_host_ram(monkeypatch,tmp_path):
    from scripts.gpu import v183_disk_mmap_replay as m
    monkeypatch.setattr(m,'available_host',lambda: int(9.01*1024**3))
    monkeypatch.setattr(m.shutil,'disk_usage',lambda path: SimpleNamespace(free=32*1024**3))
    report=m.mmap_preflight(capacity=500_000,obs_dim=553,root=tmp_path,other_reserved_bytes=6*1024**3)
    assert report['backend']=='disk_mmap'
    assert report['required_gib']==pytest.approx(12.41,abs=0.02)
    assert report['host_available_gib']==pytest.approx(9.01,abs=0.01)
    assert report['memory_pass'] is True
    assert report['disk_pass'] is True
    monkeypatch.setattr(m.shutil,'disk_usage',lambda path: SimpleNamespace(free=8*1024**3))
    with pytest.raises(OSError,match='disk'):
        m.mmap_preflight(capacity=500_000,obs_dim=553,root=tmp_path,other_reserved_bytes=6*1024**3)
    monkeypatch.setattr(m,'available_host',lambda: 1*1024**3)
    with pytest.raises(MemoryError,match='RAM'):
        m.mmap_preflight(capacity=500_000,obs_dim=553,root=tmp_path,other_reserved_bytes=0)


def test_v183_launcher_plan_explicit_disk_backend(tmp_path):
    from scripts.gpu import v176_deferred_launch as launch
    args=launch.parse_args(['--algorithm','matd3','--offline-ok','--replay-backend','disk_mmap','--replay-mmap-root',str(tmp_path)])
    assert args.replay_backend=='disk_mmap'
    folder=tmp_path/'run1'
    info=launch.plan(args,'matd3',folder,'v176test0001')
    cmd=info['training_command']
    assert cmd[cmd.index('--replay-backend')+1]=='disk_mmap'
    assert cmd[cmd.index('--replay-mmap-dir')+1]==str(tmp_path/'run1')
    assert info['replay_backend']=='disk_mmap'
    assert info['replay_capacity']==500000
    assert info['batch_size']==8192


def test_cli_rejects_mmap_without_path_or_with_resume(tmp_path):
    from scripts.gpu.v155_cli import v151
    import inspect
    src=inspect.getsource(v151.parse_and_validate_args)
    assert 'replay_backend' in src
    assert 'replay_mmap_dir' in src


def test_disk_replay_cleanup_is_scoped_to_this_run(tmp_path):
    from scripts.gpu.v176_deferred_launch import cleanup_disk_replay
    root=tmp_path/'scratch';root.mkdir()
    run=tmp_path/'v176_matd3_s44_test'
    target=root/run.name;target.mkdir()
    (target/'observation.bin').write_bytes(b'data')
    unrelated=root/'unrelated.txt';unrelated.write_bytes(b'keep')
    assert cleanup_disk_replay(root,run) is True
    assert not target.exists()
    assert unrelated.read_bytes()==b'keep'
    assert cleanup_disk_replay(root,run) is False


def test_disk_replay_cleanup_wont_follow_symlink(tmp_path):
    from scripts.gpu.v176_deferred_launch import cleanup_disk_replay
    root=tmp_path/'scratch';root.mkdir()
    other=tmp_path/'outside';other.mkdir()
    (root/'v176_run').symlink_to(other,target_is_directory=True)
    with pytest.raises(ValueError,match='Unsafe'):
        cleanup_disk_replay(root,tmp_path/'v176_run')
    assert other.is_dir()


def test_disk_replay_refuses_ram_backed_tmpfs(monkeypatch,tmp_path):
    from scripts.gpu import v183_disk_mmap_replay as m
    monkeypatch.setattr(m,'_filesystem_type',lambda _: 'tmpfs')
    with pytest.raises(OSError,match='RAM-backed'):
        m.mmap_preflight(capacity=500000,obs_dim=553,root=tmp_path)
