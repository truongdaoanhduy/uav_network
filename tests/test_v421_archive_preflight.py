"""Fail before creating archive state when requested dependencies are missing."""
from importlib import util

import pytest

from baselines_clean.log_archiver_v420 import LogArchiverV420


@pytest.mark.parametrize('missing', ['zstandard', 'pyarrow', 'huggingface_hub'])
def test_missing_archive_dependency_fails_before_files_or_worker(tmp_path, monkeypatch, missing):
    original = util.find_spec
    monkeypatch.setattr(util, 'find_spec', lambda name: None if name == missing else original(name))
    root = tmp_path / 'new-run'
    with pytest.raises(RuntimeError, match=missing):
        LogArchiverV420(root, repo_id='owner/private-logs')
    assert not root.exists()


def test_local_compression_does_not_require_huggingface_hub(tmp_path, monkeypatch):
    original = util.find_spec
    monkeypatch.setattr(util, 'find_spec', lambda name: None if name == 'huggingface_hub' else original(name))
    archiver = LogArchiverV420(tmp_path)
    try:
        assert archiver.repo_id is None
    finally:
        archiver.close()
