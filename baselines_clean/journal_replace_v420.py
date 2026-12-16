"""Recoverable replacement of archived history plus its mutable JSONL tail.

The intent is outside the shard directory, so retiring shards cannot hide it.
Readers complete an interrupted replacement before observing either history.
Caller holds the journal flock throughout all entry points here.
"""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
from baselines_clean.compressed_journal_v420 import _atomic,archive_dir


def _intent_path(path):return Path(path).with_name(Path(path).name+'.replace_intent.json')


def _sync_directory(path):
    descriptor=os.open(Path(path).parent,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _retire(path,data):
    folder=archive_dir(path);name=data['discarded']
    if Path(name).name!=name or not name.startswith(folder.name+'.discarded_'):
        raise ValueError('Unsafe journal replacement archive name')
    destination=folder.with_name(name)
    if folder.exists():
        if destination.exists():raise ValueError('Ambiguous journal replacement archives')
        os.replace(folder,destination)
        _sync_directory(folder)


def recover_replacement(path):
    path=Path(path);intent=_intent_path(path)
    if not intent.exists():return
    data=json.loads(intent.read_text())
    if data.get('schema')!='V420_JOURNAL_REPLACE_1':raise ValueError('Invalid journal replacement intent')
    payload=bytes.fromhex(data['payload_hex'])
    if hashlib.sha256(payload).hexdigest()!=data['sha256']:
        raise ValueError('Corrupt journal replacement intent')
    _retire(path,data)
    if payload:_atomic(path,payload)
    else:path.unlink(missing_ok=True);_sync_directory(path)
    intent.unlink();_sync_directory(intent)


def replace_history_locked(path,lines,publish_tail):
    path=Path(path);folder=archive_dir(path)
    if not folder.exists():
        publish_tail(path,lines);_sync_directory(path);return
    payload=('\n'.join(lines)+'\n').encode('utf8') if lines else b''
    data=dict(schema='V420_JOURNAL_REPLACE_1',payload_hex=payload.hex(),
              sha256=hashlib.sha256(payload).hexdigest(),
              discarded=folder.name+'.discarded_'+uuid4().hex)
    intent=_intent_path(path)
    _atomic(intent,json.dumps(data,separators=(',',':')).encode('utf8'))
    _retire(path,data)
    publish_tail(path,lines)
    _sync_directory(path)
    intent.unlink();_sync_directory(intent)
