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


def test_code_only_archive_can_omit_declared_non_runtime_demo_gif(snapshot):
    (snapshot/'img/visualization.gif').unlink(missing_ok=True)
    assert verify_upstream_source(snapshot)==PIN

def test_present_optional_demo_asset_is_still_checksum_verified(snapshot):
    (snapshot/'img/visualization.gif').write_bytes(b'changed-demo-image')
    with pytest.raises(ValueError,match='checksum'):
        verify_upstream_source(snapshot)


def test_optional_declaration_cannot_hide_a_runtime_source(snapshot,tmp_path,monkeypatch):
    import json
    import scripts.maintenance.upstream_source_v421 as source
    manifest=json.loads(source.MANIFEST.read_text())
    manifest['optional_non_runtime_files']=['phy/a2a.py']
    path=tmp_path/'manifest.json';path.write_text(json.dumps(manifest))
    monkeypatch.setattr(source,'MANIFEST',path)
    (snapshot/'phy/a2a.py').unlink()
    with pytest.raises(ValueError,match='optional.*non-runtime'):
        source.verify_upstream_source(snapshot)


def test_absent_optional_asset_cannot_be_replaced_by_a_dangling_link(snapshot):
    asset=snapshot/'img/visualization.gif';asset.unlink(missing_ok=True)
    asset.symlink_to(snapshot/'missing.gif')
    with pytest.raises(ValueError,match='missing/linked'):
        verify_upstream_source(snapshot)
