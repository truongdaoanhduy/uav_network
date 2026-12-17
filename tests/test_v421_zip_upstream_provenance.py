"""Removing Git metadata cannot weaken original-source integrity checks."""
import shutil
from pathlib import Path
import pytest
from scripts.maintenance.upstream_source_v421 import verify_upstream_source,PIN

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def snapshot(tmp_path):
    source=ROOT/'third_party/UavNetSim'
    destination=tmp_path/'original'
    shutil.copytree(source,destination,
        ignore=shutil.ignore_patterns('.git','__pycache__','.pytest_cache','.ruff_cache'))
    assert not (destination/'.git').exists()
    return destination

def test_archive_without_git_keeps_verified_upstream_identity(snapshot):
    assert verify_upstream_source(snapshot)==PIN

@pytest.mark.parametrize('kind',['change','missing','extra'])
def test_archive_integrity_check_rejects_tampering(snapshot,kind):
    file=snapshot/'phy/a2a.py'
    if kind=='change':file.write_text(file.read_text()+'\n# modified\n')
    if kind=='missing':file.unlink()
    if kind=='extra':(snapshot/'phy/unrecorded.py').write_text('injected=True\n')
    with pytest.raises(ValueError,match='checksum|missing|undeclared'):
        verify_upstream_source(snapshot)
