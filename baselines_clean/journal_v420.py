"""Atomic journal repair: retain complete rows and expose interior corruption."""
import json
import os
from pathlib import Path
from uuid import uuid4
from baselines_clean.compressed_journal_v420 import journal_lock,archived_bytes,has_archives,append_records
from baselines_clean.journal_replace_v420 import replace_history_locked


def _replace_jsonl_tail(path,lines):
    path=Path(path)
    if not lines:
        path.unlink(missing_ok=True);return
    temp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        with temp.open('w',encoding='utf8') as stream:
            stream.write('\n'.join(lines)+'\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)


def replace_jsonl(path,lines):
    with journal_lock(path):
        replace_history_locked(path,lines,_replace_jsonl_tail)


def read_jsonl_lines(path,*,repair_tail=False):
    with journal_lock(path):
        return _read_locked(path,repair_tail=repair_tail)


def _read_locked(path,*,repair_tail=False):
    path=Path(path)
    if not path.exists() and not has_archives(path):return []
    raw=archived_bytes(path)+(path.read_bytes() if path.exists() else b'');pieces=raw.splitlines(keepends=True);lines=[];torn=None
    for i,piece in enumerate(pieces):
        try:
            line=piece.decode('utf8').rstrip('\r\n')
            value=json.loads(line)
            if not isinstance(value,dict):raise ValueError('Expected a JSON object')
        except (UnicodeDecodeError,json.JSONDecodeError,ValueError) as error:
            if i!=len(pieces)-1 or piece.endswith(b'\n'):
                raise ValueError(f'Corrupt JSONL record {i+1} in {path.name}') from error
            torn=piece;break
        lines.append(line)
    if repair_tail and raw and (torn is not None or not raw.endswith(b'\n')):
        if torn is not None:
            path.with_name(path.name+'.torn_tail_'+uuid4().hex+'.bin').write_bytes(torn)
        replace_history_locked(path,lines,_replace_jsonl_tail)
    return lines
