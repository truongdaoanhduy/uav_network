"""Read-only V191 generic W&B/HF telemetry shard restoration.

Reconstructs exactly the original JSONL bytes, with no interpolation, from
HF's content-addressed ZIPs (episodes, reward, optimizer, validation, test,
progress).  Checks each ZIP's hash, manifest and contiguous byte offsets.
Never modifies an existing source, artifact or W&B run.
"""
from __future__ import annotations

import io
import hashlib
import json
from pathlib import Path
import re
from typing import Callable
import zipfile

STREAMS=('episodes','reward','optimizer','validation','test','progress','episode_windows')


def restore_stream(stream:str,shards:list[str],fetch:Callable[[str],Path],target:Path)->dict:
    if stream not in STREAMS:raise ValueError('Unknown stream')
    if not shards:raise ValueError('No '+stream+' archives')
    pattern=re.compile(r'^'+re.escape(stream)+r'_([0-9]{12})_([0-9]{12})_([a-f0-9]{12})\.zip$')
    parts=[]
    for path in shards:
        m=pattern.fullmatch(Path(path).name)
        if not m:raise ValueError('Bad '+stream+' archive filename: '+path)
        parts.append((int(m[1]),int(m[2]),m[3],path))
    parts.sort()
    if len({p[0] for p in parts})!=len(parts):raise ValueError('Duplicate shard start')
    target=Path(target)
    if target.exists():raise FileExistsError('Refusing to overwrite raw data')
    target.parent.mkdir(parents=True,exist_ok=True)
    expected=0
    rows=0
    sha=hashlib.sha256()
    try:
        with target.open('xb') as out:
            for start,end,hashprefix,path in parts:
                if start!=expected or end<=start:
                    raise ValueError('Missing/overlapping '+stream+' bytes')
                blob=Path(fetch(path)).read_bytes()
                if hashlib.sha256(blob).hexdigest()[:12]!=hashprefix:
                    raise ValueError('Bad '+stream+' ZIP checksum')
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    raw=z.read(stream+'.jsonl')
                    meta=json.loads(z.read('SHA256_MANIFEST.json'))
                if (meta['stream']!=stream or meta['start_byte']!=start
                    or meta['end_byte']!=end or end-start!=len(raw)
                    or meta['raw_sha256']!=hashlib.sha256(raw).hexdigest()
                    or meta['rows']!=raw.count(b'\n') or not raw.endswith(b'\n')):
                    raise ValueError('Invalid '+stream+' archive manifest')
                out.write(raw)
                sha.update(raw)
                rows+=meta['rows']
                expected=end
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return dict(stream=stream,shards=len(parts),bytes=expected,rows=rows,sha256=sha.hexdigest())


def restore_from_hf(repo:str,runid:str,label:str,algorithm:str,seed:int,folder:Path,
                    *,streams:tuple[str,...]=STREAMS)->list[dict]:
    from huggingface_hub import HfApi,hf_hub_download
    paths=HfApi().list_repo_files(repo,repo_type='dataset')
    prefix=f'runs/{runid}/{label.lower()}/{algorithm}/seed-{int(seed)}/logs/'
    result=[]
    for stream in streams:
        names=[p for p in paths if p.startswith(prefix+stream+'_')]
        if not names:
            if stream in ('episodes','reward','optimizer','validation'):
                raise ValueError('Required raw telemetry missing from HF: '+stream)
            continue
        path=Path(folder)/(stream+'.jsonl')
        result.append(restore_stream(stream,names,
            lambda p:Path(hf_hub_download(repo,p,repo_type='dataset')),path))
    return result
