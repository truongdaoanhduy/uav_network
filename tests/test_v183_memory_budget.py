"""Regression for Kaggle 30 GiB cgroup vs 9.01 GiB global MemAvailable."""
from pathlib import Path
import pytest
from scripts.gpu import v140_training_recipe as budget


class FakePath:
    def __init__(self, path, contents):
        self.name=str(path)
        self.contents=contents
    def read_text(self):
        if self.name not in self.contents:
            raise FileNotFoundError(self.name)
        return self.contents[self.name]


def memory_fs(monkeypatch, entries):
    root='/sys/fs/cgroup/'
    files={'/proc/meminfo': 'MemTotal: 150000000 kB\nMemAvailable: 9447669 kB\n'}
    files.update({root+k:v for k,v in entries.items()})
    monkeypatch.setattr(budget,'Path',lambda s:FakePath(s,files))


def test_cgroup_v2_quota_overrides_global_shared_node(monkeypatch):
    # Exactly the situation suggested by the user-provided Kaggle UI.
    limit=30*1024**3;used=592_500*1024
    memory_fs(monkeypatch,{'memory.max':str(limit),'memory.current':str(used)})
    info=budget.host_memory_diagnostics()
    assert info['source']=='cgroup_v2'
    assert info['limit_bytes']==limit
    assert budget.available_host()==limit-used
    report=budget.replay_preflight(capacity=500000,obs_dim=553,device='cpu',compact=True)
    assert report['pass_memory'] and report['available_gib']>29


def test_cgroup_v1_quota_supported(monkeypatch):
    memory_fs(monkeypatch,{'memory/memory.limit_in_bytes':str(30*1024**3),
                             'memory/memory.usage_in_bytes':str(1*1024**3)})
    assert budget.host_memory_diagnostics()['source']=='cgroup_v1'
    assert budget.available_host()==29*1024**3


def test_unlimited_cgroup_uses_node_available_and_refuses(monkeypatch):
    memory_fs(monkeypatch,{'memory.max':'max','memory.current':'1'})
    assert budget.host_memory_diagnostics()['source']=='host_meminfo'
    with pytest.raises(MemoryError,match='12.41 GiB plus 4.0 GiB'):
        budget.replay_preflight(capacity=500000,obs_dim=553,device='cpu',compact=True)


def test_limited_cgroup_refuses_with_headroom(monkeypatch):
    memory_fs(monkeypatch,{'memory.max':str(15*1024**3),'memory.current':str(2*1024**3)})
    with pytest.raises(MemoryError):
        budget.replay_preflight(capacity=500000,obs_dim=553,device='cpu',compact=True)


def test_invalid_cgroup_is_not_trusted(monkeypatch):
    memory_fs(monkeypatch,{'memory.max':str(2**63-4096),'memory.current':'0'})
    assert budget.host_memory_diagnostics()['source']=='host_meminfo'


def test_cgroup_cannot_exceed_physical_memtotal(monkeypatch):
    memory_fs(monkeypatch,{'memory.max':str(300*1024**3),'memory.current':str(1*1024**3)})
    assert budget.host_memory_diagnostics()['source']=='host_meminfo'
