"""Release packaging metadata must not invalidate source hashes or hide keys."""
import hashlib
import json
from pathlib import Path


def test_git_free_source_manifest_ignores_release_envelope_only(tmp_path,monkeypatch):
    from scripts.maintenance import verify_source_manifests as verifier
    root=tmp_path
    (root/'research/zhang_xue').mkdir(parents=True)
    (root/'worker.py').write_text('value=1\n')
    (root/'PACKAGE_INFO.json').write_text('{"commit":"example"}')
    (root/'PACKAGE_CONTENTS_SHA256.json').write_text('{}')
    digest=hashlib.sha256(b'value=1\n').hexdigest()
    (root/'SOURCE_SHA256_MANIFEST.json').write_text(json.dumps({'worker.py':digest}))
    (root/'research/zhang_xue/SHA256_MANIFEST.json').write_text('{}')
    monkeypatch.setattr(verifier,'ROOT',root)
    assert verifier.run(update=False)==0
    (root/'unexpected_credentials.txt').write_text('not a source file')
    assert verifier.run(update=False)==1


def test_source_inventory_keeps_credential_like_unknown_files_visible(tmp_path):
    from scripts.maintenance.source_inventory import source_paths
    (tmp_path/'PACKAGE_INFO.json').write_text('{}')
    (tmp_path/'private.key').write_text('synthetic key')
    assert 'private.key' in source_paths(tmp_path)
