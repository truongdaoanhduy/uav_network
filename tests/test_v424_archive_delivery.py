"""V424 delivery includes the lossless journal and its Parquet analysis view."""
import hashlib
import json
from types import SimpleNamespace
from baselines_clean.journal_v420 import append_records, read_jsonl_lines
from baselines_clean.telemetry_v424 import archiver


class API:
    def __init__(self):
        self.operations = []
    def create_repo(self, **kwargs):
        assert kwargs['private']
    def repo_info(self, **kwargs):
        return SimpleNamespace(private=True)
    def create_commit(self, **kwargs):
        self.operations.extend(kwargs['operations'])
        return SimpleNamespace(oid='verified-fake-commit')


def test_v424_archive_preserves_and_uploads_both_journal_representations(tmp_path):
    rows = [dict(step=1, reward=1.25, nested=[None, {'value': 7}])]
    path = tmp_path/'training_diagnostics.jsonl'
    append_records(path, rows)
    (tmp_path/'complete_v424.json').write_text('{"complete":true}')
    args = SimpleNamespace(hf_log_repo=None, hf_log_visibility='private',
                           log_archive_bytes=1, hf_upload_interval_s=180)
    archive = archiver(args, tmp_path)
    archive.close()
    api = API()
    archive.api = api
    archive.repo_id = 'owner/private-test'
    archive.process(force=True)
    uploaded = {op.path_in_repo: op.path_or_fileobj for op in api.operations}
    assert any(name.endswith('.parquet') for name in uploaded)
    assert any(name.endswith('.jsonl.zst') for name in uploaded)
    manifest = json.loads(uploaded[archive.prefix+'/archive_manifest_v421.json'])
    for name, sha in manifest['files'].items():
        assert hashlib.sha256(uploaded[archive.prefix+'/'+name]).hexdigest() == sha
        assert (tmp_path/name).is_file()  # Remote delivery never prunes the local canonical copy.
    assert [json.loads(line) for line in read_jsonl_lines(path)] == rows
    assert archive.state['compression']['standard_json'] == 'zstd-12'
