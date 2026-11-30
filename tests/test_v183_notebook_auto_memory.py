"""V183 Kaggle notebook contract: selects actual memory quota, safe fallback."""
import json
from pathlib import Path
import pytest
from scripts.maintenance.export_v183_kaggle_notebook import export

ROOT=Path(__file__).resolve().parents[1]


def test_v183_notebook_standalone_and_no_secrets(tmp_path):
    nb=json.loads(export(tmp_path/'safe.ipynb').read_text())
    texts=[''.join(c['source']) for c in nb['cells']]
    conf=texts[1]
    assert 'RUN_FULL_FLOW = False' in conf
    assert 'REPLAY_MODE = "auto"' in conf
    assert 'GPU_LAYOUT = "split"' in conf
    assert 'experiment/v183-kaggle-r500k-auto-memory-20261201' in conf
    assert 'ALGORITHM = "matd3"' in conf
    assert 'kaggle_secrets' in texts[3]
    assert 'cwd=ROOT' in texts[2]
    assert 'mmap_preflight' in texts[4]
    assert 'replay_preflight' in texts[4]
    assert 'host_memory_diagnostics' in texts[4]
    assert 'REPLAY_BACKEND=="disk_mmap"' in texts[4]
    assert '--replay-backend' in texts[5]
    assert '--replay-mmap-root' in texts[5]
    assert 'kaggle_v183_launcher.log' in texts[5]
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'nb-{i}','exec')
    assert not any('KGAT_' in s or 'KAGGLE_API_TOKEN' in s for s in texts)


def test_template_export_refuses_wrong_suffix(tmp_path):
    with pytest.raises(ValueError):export(tmp_path/'wrong.txt')


def _backend_decision(monkeypatch, *, ram_ok:bool, disk_ok:bool):
    from types import SimpleNamespace
    nb=json.loads((ROOT/'notebooks/UAV_V183_E4096_B8192_R500K_KAGGLE_AUTO_MEMORY.ipynb.json').read_text())
    source=''.join(nb['cells'][4]['source'])
    start=source.index('assert REPLAY_MODE in (')
    stop=source.index('assert shutil.disk_usage(',start)
    decision=source[start:stop]
    class FakePath:
        def __init__(self,name):self.name=name
        def is_dir(self):return True
        def __str__(self):return self.name
    calls=[]
    def ram_preflight(**kwargs):
        calls.append(('ram',kwargs['capacity']))
        if not ram_ok:raise MemoryError('shared-node-only memory estimate')
        return {'device':'cpu','pass_memory':True}
    def disk_preflight(**kwargs):
        calls.append(('disk',kwargs['capacity']))
        if not disk_ok:raise OSError('insufficient space')
        return {'backend':'disk_mmap','pass_memory':True,'disk_pass':True}
    ns={'REPLAY_MODE':'auto',
        'host_memory_diagnostics':lambda:{'source':'cgroup_v2', 'available_bytes':29*1024**3,'MemAvailable':9*1024**3},
        'replay_preflight':ram_preflight,'mmap_preflight':disk_preflight,
        'pathlib':SimpleNamespace(Path=FakePath)}
    exec(compile(decision,'nb-auto-replay-decision','exec'),ns)
    return ns,calls


def test_notebook_keeps_cpu_ram_when_cgroup_preflight_passes(monkeypatch):
    ns,calls=_backend_decision(monkeypatch,ram_ok=True,disk_ok=True)
    assert ns['REPLAY_BACKEND']=='cpu_ram'
    assert ns['REPLAY_MMAP_ROOT'] is None
    assert calls==[('ram',500000)]


def test_notebook_falls_back_to_exact_disk_on_low_ram(monkeypatch):
    ns,calls=_backend_decision(monkeypatch,ram_ok=False,disk_ok=True)
    assert ns['REPLAY_BACKEND']=='disk_mmap'
    assert str(ns['REPLAY_MMAP_ROOT'])=='/kaggle/temp'
    assert calls==[('ram',500000),('disk',500000)]


def test_notebook_refuses_if_both_ram_and_disk_insufficient(monkeypatch):
    with pytest.raises(RuntimeError,match='No disk'):
        _backend_decision(monkeypatch,ram_ok=False,disk_ok=False)


def test_kaggle_root_imports_disk_replay_helper_without_script_dir_in_path():
    """Kaggle cell imports scripts.gpu.v183_disk_mmap_replay before launching runner."""
    import subprocess, sys, os
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    process=subprocess.run(
        [sys.executable,'-c','from scripts.gpu.v183_disk_mmap_replay import mmap_preflight; print("OK")'],
        cwd=ROOT,env=env,text=True,capture_output=True,timeout=30,
    )
    assert process.returncode==0,process.stderr
    assert process.stdout.strip()=='OK'
