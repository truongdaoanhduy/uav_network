"""Importing optional view modules must work without warp-lang installed."""
import subprocess
import sys


def test_view_modules_import_when_warp_is_unavailable():
    code='''
import sys, importlib, pkgutil
sys.modules['warp']=None
import zhang_xue.gpu as g
names=[m.name for m in pkgutil.iter_modules(g.__path__) if m.name.startswith('network_view_v411_')]
assert len(names)==11
for name in names:importlib.import_module('zhang_xue.gpu.'+name)
'''
    result=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True)
    assert result.returncode==0,result.stderr
