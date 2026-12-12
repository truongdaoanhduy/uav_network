"""D2-C18: both public import orders should work in fresh interpreters."""
import os
import subprocess
import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('statement',[
    'from uav_network.algorithms.baselines import vanilla_masac; assert vanilla_masac.VanillaMASAC',
    'from uav_network.algorithms.baselines import vanilla; assert vanilla.VanillaMASAC',
    'from uav_network.algorithms.baselines.vanilla import VanillaMASAC; assert VanillaMASAC',
    'from uav_network.algorithms.baselines.vanilla_masac import VanillaMASAC; assert VanillaMASAC',
    'import uav_network.algorithms.baselines.vanilla_masac as vm; import uav_network.algorithms.baselines.vanilla as v; assert v.VanillaMASAC is vm.VanillaMASAC',
])
def test_public_import_paths_dont_cycle(statement):
    p=subprocess.run([sys.executable,'-c',statement],cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT)},capture_output=True,text=True,timeout=20)
    assert p.returncode==0,p.stderr[-1200:]
