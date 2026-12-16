"""A reviewed legacy exception expires immediately when its bytes change."""
import hashlib
import json


def recorded_legacy_line_debt(root,path,payload):
    inventory=root/'configs/governance/legacy_line_debt_v420.json'
    if not inventory.is_file():return False
    data=json.loads(inventory.read_text())
    if data.get('schema')!='V420_IMMUTABLE_LEGACY_LINE_DEBT_1':
        raise ValueError('Invalid legacy line-debt inventory schema')
    entry=data['entries'].get(path)
    return bool(entry and entry.get('reason')
                and entry.get('sha256')==hashlib.sha256(payload).hexdigest()
                and entry.get('lines')==len(payload.decode('utf8').splitlines()))


def recorded_legacy_artifact_debt(root,path,payload):
    inventory=root/'configs/governance/legacy_artifact_debt_v420.json'
    if not inventory.is_file():return False
    data=json.loads(inventory.read_text())
    if data.get('schema')!='V420_IMMUTABLE_LEGACY_ARTIFACT_DEBT_1':
        raise ValueError('Invalid legacy artifact-debt inventory schema')
    entry=data['entries'].get(path)
    return bool(entry and entry.get('reason')
                and entry.get('sha256')==hashlib.sha256(payload).hexdigest()
                and entry.get('bytes')==len(payload))
