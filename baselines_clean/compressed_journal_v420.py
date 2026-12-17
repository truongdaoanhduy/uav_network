"""Locked JSONL tails with immutable, lossless Zstd shards and Parquet tables.

A pending raw shard is indexed before compression. Readers can recover it after
preemption. Only the completed frame + hash-checked index replaces that shard.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


@contextmanager
def journal_lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_name(path.name+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            recover_rotation(path)
            from baselines_clean.journal_replace_v420 import recover_replacement
            recover_replacement(path)
            yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def archive_dir(path):return Path(path).with_name(Path(path).name+'.shards')


def _index(path):
    file=archive_dir(path)/'index.json'
    return json.loads(file.read_text()) if file.exists() else dict(schema='V420_JSONL_SHARDS_1',shards=[])


def _atomic(path,payload):
    path=Path(path);temp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        with temp.open('wb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
        directory=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:temp.unlink(missing_ok=True)


def append_records(path,records):
    if not records:return
    path=Path(path)
    data=''.join(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n' for row in records)
    with journal_lock(path):
        with path.open('a',encoding='utf8') as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())


def archived_bytes(path):
    """Caller holds the journal lock. Never trusts an unchecked compressed file."""
    result=[];folder=archive_dir(path)
    for entry in _index(path)['shards']:
        payload=(folder/entry['file']).read_bytes()
        if entry.get('compression')=='zstd':
            import zstandard as zstd
            payload=zstd.ZstdDecompressor().decompress(payload,max_output_size=entry['raw_bytes'])
        if hashlib.sha256(payload).hexdigest()!=entry['raw_sha256']:
            raise ValueError('Corrupt compressed journal shard: '+entry['file'])
        result.append(payload)
    return b''.join(result)


def has_archives(path):return (archive_dir(path)/'index.json').exists()


def retire_archives(path):
    """Caller holds lock. Keep discarded future bytes for forensic review."""
    folder=archive_dir(path)
    if folder.exists():os.replace(folder,folder.with_name(folder.name+'.discarded_'+uuid4().hex))


def _flatten(row,prefix=''):
    result={}
    for key,value in row.items():
        name=prefix+key
        if isinstance(value,dict):result.update(_flatten(value,name+'.'))
        elif value is None or isinstance(value,(float,int,str,bool)):result[name]=value
    return result


def compact_journal(path,*,minimum_bytes=8*1024*1024,force=False):
    """CPU worker only. Returns immutable compressed files for batched upload."""
    import zstandard as zstd
    import pyarrow as pa
    import pyarrow.parquet as pq
    path=Path(path);folder=archive_dir(path)
    with journal_lock(path):
        index=_index(path)
        raw=path.read_bytes() if path.exists() else b''
        complete=raw[:raw.rfind(b'\n')+1]
        if complete and (force or len(complete)>=minimum_bytes):
            # Validate full rows before publishing a shard or changing the tail.
            for line in complete.splitlines():json.loads(line)
            folder.mkdir(parents=True,exist_ok=True)
            number=len(index['shards']);digest=hashlib.sha256(complete).hexdigest()
            name=f'{number:08d}_{digest[:16]}.pending.jsonl'
            _atomic(folder/name,complete)
            entry=dict(file=name,raw_bytes=len(complete),raw_sha256=digest,compression='none')
            index['shards'].append(entry)
            # Index and tail are committed together with a recovery intent.
            intent=folder/'rotation_intent.json'
            _atomic(intent,json.dumps(dict(index=index,tail_hex=raw[len(complete):].hex(),
                                           original_sha256=hashlib.sha256(raw).hexdigest())).encode())
            _atomic(path,raw[len(complete):])
            _atomic(folder/'index.json',json.dumps(index).encode())
            _durable_unlink(intent)
        pending=[(dict(e),(folder/e['file']).read_bytes())
                 for e in index['shards'] if e['compression']=='none']
    for entry,raw in pending:
        _publish_pending(path,entry,raw,zstd,pa,pq)
    with journal_lock(path):
        return [folder/e['file'] for e in _index(path)['shards'] if e['compression']=='zstd']


def _durable_unlink(path):
    path=Path(path);path.unlink(missing_ok=True)
    descriptor=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _publish_pending(path,entry,raw,zstd,pa,pq):
    if hashlib.sha256(raw).hexdigest()!=entry['raw_sha256']:
        raise ValueError('Pending shard hash mismatch')
    compressed=zstd.ZstdCompressor(level=12,write_checksum=True).compress(raw)
    final=entry['file'].replace('.pending.jsonl','.jsonl.zst')
    rows=[]
    for line in raw.splitlines():
        flat=_flatten(json.loads(line))
        # Scalar columns are an analysis view; the exact raw record retains
        # lists, nested records, nulls and dotted-key collisions losslessly.
        flat['__raw_json_v421']=line.decode('utf8')
        rows.append(flat)
    keys=sorted({key for row in rows for key in row})
    table=pa.Table.from_pylist([{key:row.get(key) for key in keys} for row in rows])
    # A checkpoint rollback may retire the original folder during compression.
    # Stage outside that folder, then revalidate the indexed entry under lock.
    temporary=path.with_name(path.name+'.'+uuid4().hex+'.parquet.tmp')
    try:
        pq.write_table(table,temporary,compression='zstd',compression_level=12)
        with temporary.open('rb') as stream:os.fsync(stream.fileno())
        with journal_lock(path):
            index=_index(path)
            current=next((e for e in index['shards'] if e['file']==entry['file']),None)
            if current is None:return
            if current['raw_sha256']!=entry['raw_sha256']:
                raise ValueError('Pending journal identity changed during compression')
            folder=archive_dir(path)
            parquet=folder/final.replace('.jsonl.zst','.parquet')
            _atomic(folder/final,compressed)
            os.replace(temporary,parquet)
            current.update(file=final,compression='zstd',compressed_bytes=len(compressed),
                compressed_sha256=hashlib.sha256(compressed).hexdigest(),rows=len(rows),
                parquet_file=parquet.name,parquet_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest())
            _atomic(folder/'index.json',json.dumps(index,indent=2).encode())
            _durable_unlink(folder/entry['file'])
    finally:temporary.unlink(missing_ok=True)



def recover_rotation(path):
    """Caller holds lock. A saved intent completes either interrupted ordering."""
    path=Path(path);folder=archive_dir(path);intent=folder/'rotation_intent.json'
    if not intent.exists():return
    data=json.loads(intent.read_text());tail=bytes.fromhex(data['tail_hex'])
    raw=path.read_bytes() if path.exists() else b''
    if raw!=tail and hashlib.sha256(raw).hexdigest()!=data['original_sha256']:
        raise ValueError('Journal changed during interrupted rotation')
    _atomic(path,tail);_atomic(folder/'index.json',json.dumps(data['index']).encode());_durable_unlink(intent)
