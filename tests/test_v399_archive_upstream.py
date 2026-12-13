"""Source ZIP verification retains pin and byte checks without Git metadata."""
from pathlib import Path
import pytest
from scripts.gpu.v309_uavnetsim_borrowed_contract import read_pinned_upstream
from scripts.gpu.generate_v311_uavnetsim_source import build_snapshot, render_module, OUTPUT
from scripts.gpu.v309_uavnetsim_borrowed_contract import verify_pinned_upstream_files
import shutil


def test_archive_upstream_config_is_read_from_byte_verified_pinned_source():
    root = Path(__file__).resolve().parents[1]
    data = read_pinned_upstream(root)
    assert data['commit'] == 'c2703f24eb58cdb557a5f67ded5c7b0368a964ed'
    assert len(data['watched_sha256']) == 18
    assert data['constants']['tx_power_w'] == 0.1


def test_generator_check_is_identical_without_git_metadata():
    values, hashes = build_snapshot()
    assert render_module(values, hashes) == OUTPUT.read_text()


def test_archive_verification_still_rejects_one_byte_source_changes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    rel = 'utils/config.py'
    target = tmp_path / 'third_party/UavNetSim' / rel
    target.parent.mkdir(parents=True)
    shutil.copyfile(root / 'third_party/UavNetSim' / rel, target)
    verify_pinned_upstream_files(tmp_path, (rel,))
    with target.open('ab') as out:
        out.write(b'\n')
    with pytest.raises(RuntimeError, match='modified relative to pin'):
        verify_pinned_upstream_files(tmp_path, (rel,))
