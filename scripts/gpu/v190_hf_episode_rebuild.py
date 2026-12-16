"""Restore the V190 raw completed-episode JSONL from immutable HF ZIP shards.

This is read-only on Hugging Face and never writes to W&B or a finished run.
Reaggregates any requested episode window sizes without GPU or retraining.
"""
from __future__ import annotations
import argparse
import io
import hashlib
import json
import re
from pathlib import Path
from typing import Callable
import zipfile

from scripts.gpu.v190_episode_observability import rebuild,windows_from_string

FILENAME=re.compile(r'^episodes_([0-9]{12})_([0-9]{12})_([0-9a-f]{12})\.zip$')


def restore(shards:list[str],fetch:Callable[[str],Path],destination:Path)->int:
    """Fail closed on reordered/missing, corrupt or duplicated archive bytes."""
    if not shards:raise ValueError('No raw episode archives in HF source')
    entries=[]
    for path in shards:
        match=FILENAME.fullmatch(Path(path).name)
        if match is None:raise ValueError('Unexpected raw episode shard name: '+path)
        entries.append((int(match[1]),int(match[2]),match[3],path))
    entries.sort()
    if len({e[0] for e in entries})!=len(entries):
        raise ValueError('Duplicate raw shard offsets')
    if Path(destination).exists():raise FileExistsError('Refusing to replace raw episode data')
    expected=0
    count=0
    destination.parent.mkdir(parents=True,exist_ok=True)
    try:
        with Path(destination).open('xb') as output:
            for start,end,sha_prefix,path in entries:
                if start!=expected or end<=start:
                    raise ValueError(f'Missing/overlapping raw episode bytes at {expected}->{start}')
                blob=Path(fetch(path)).read_bytes()
                if hashlib.sha256(blob).hexdigest()[:12]!=sha_prefix:
                    raise ValueError('ZIP SHA mismatch: '+path)
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    raw=z.read('episodes.jsonl')
                    meta=json.loads(z.read('SHA256_MANIFEST.json'))
                if (meta['stream']!='episodes' or meta['start_byte']!=start
                    or meta['end_byte']!=end or end-start!=len(raw)
                    or meta['raw_sha256']!=hashlib.sha256(raw).hexdigest()
                    or not raw.endswith(b'\n')):
                    raise ValueError('HF raw episode manifest integrity violation: '+path)
                output.write(raw)
                count+=raw.count(b'\n')
                expected=end
    except BaseException:
        Path(destination).unlink(missing_ok=True)
        raise
    return count


def main(argv=None):
    p=argparse.ArgumentParser(description='Recreate arbitrary episode windows from HF (no training)')
    p.add_argument('--repo',default='duy95/uav-search-diagnostics')
    p.add_argument('--run-id',required=True)
    p.add_argument('--label',default='v157')
    p.add_argument('--algorithm',choices=('matd3','masac'),default='matd3')
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--windows',default='32,64,128')
    p.add_argument('--raw-output',required=True,type=Path)
    p.add_argument('--windows-output',required=True,type=Path)
    a=p.parse_args(argv)
    windows=windows_from_string(a.windows)
    if a.windows_output.exists():p.error('Refusing to overwrite existing window output')
    from huggingface_hub import HfApi,hf_hub_download
    prefix=f'runs/{a.run_id}/{a.label}/{a.algorithm}/seed-{a.seed}/logs/episodes_'
    shards=[f for f in HfApi().list_repo_files(a.repo,repo_type='dataset') if f.startswith(prefix)]
    count=restore(shards,lambda f:Path(hf_hub_download(a.repo,f,repo_type='dataset')),a.raw_output)
    windows_rows=rebuild(a.raw_output,windows=windows)
    with a.windows_output.open('x',encoding='utf8') as output:
        for row in windows_rows:output.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps({'episodes':count,'windows':windows,'aggregated_rows':len(windows_rows),
                      'raw':str(a.raw_output),'derived':str(a.windows_output)}))


if __name__=='__main__':main()
