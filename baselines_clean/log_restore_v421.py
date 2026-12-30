"""Verify complete HF archive bytes and raw journal hashes before publishing."""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import tempfile


def _relative(name):
    if not isinstance(name,str) or '\\' in name:raise ValueError('Unsafe archive path')
    p=PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(part in ('.','..') for part in p.parts):
        raise ValueError('Unsafe archive path')
    return p


def restore_verified_files(manifest,fetch_bytes,destination):
    from baselines_clean.journal_v420 import read_jsonl_lines
    if manifest.get('schema')!='V421_HF_ARCHIVE_MANIFEST_1' or not isinstance(manifest.get('files'),dict):
        raise ValueError('Invalid HF archive manifest')
    files=manifest['files']
    for name,digest in files.items():
        _relative(name)
        if not isinstance(digest,str) or re.fullmatch('[0-9a-f]{64}',digest) is None:
            raise ValueError('Invalid archive SHA256')
    destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Restore requires a new output directory')
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.uav-restore-',dir=destination.parent))
    records=0;journals=0
    try:
        for name,digest in files.items():
            payload=fetch_bytes(name)
            if hashlib.sha256(payload).hexdigest()!=digest:
                raise ValueError('Archive file SHA256 mismatch: '+name)
            path=stage/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
        for index in stage.glob('*.jsonl.shards/index.json'):
            data=json.loads(index.read_text())
            if data.get('schema')!='V420_JSONL_SHARDS_1':raise ValueError('Unknown journal index schema')
            for entry in data['shards']:
                name=entry['file']
                if _relative(name).name!=name:raise ValueError('Unsafe journal shard name')
                key=(index.parent/name).relative_to(stage).as_posix()
                if key not in files or entry.get('compression')!='zstd':
                    raise ValueError('Incomplete canonical journal archive: '+key)
            path=index.parent.with_name(index.parent.name[:-len('.shards')])
            records+=len(read_jsonl_lines(path));journals+=1
        import zstandard as zstd
        for compressed in (stage/'compressed_json').glob('*.json.zst'):
            output=stage/compressed.name[:-len('.zst')]
            decoder=zstd.ZstdDecompressor().decompressobj(write_size=1024*1024)
            with compressed.open('rb') as source, output.open('wb') as target:
                while chunk:=source.read(64*1024):
                    if decoder.eof:
                        raise ValueError('Trailing data after JSON archive frame')
                    target.write(decoder.decompress(chunk))
                    if decoder.unused_data:
                        raise ValueError('Trailing data after JSON archive frame')
                if not decoder.eof:
                    raise ValueError('Incomplete JSON archive frame')
            with output.open(encoding='utf8') as restored:
                json.load(restored)
        report=dict(schema='V421_LOG_RESTORE_RECEIPT_1',verified_files=len(files),
                    journals=journals,journal_records=records,prefix=manifest.get('prefix'))
        (stage/'RESTORE_RECEIPT_V421.json').write_text(json.dumps(report,indent=2)+'\n')
        os.rename(stage,destination)
        return report
    finally:
        if stage.exists():shutil.rmtree(stage)


def restore_huggingface(repo_id,prefix,destination,*,revision='main',token=None):
    from huggingface_hub import HfApi,hf_hub_download
    _relative(prefix)
    tok=token or os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_HUB_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    api=HfApi(token=tok)
    commit=api.repo_info(repo_id=repo_id,repo_type='dataset',revision=revision).sha
    # Pin every read to one commit, even if training uploads newer log shards.
    def fetch(name):
        _relative(name)
        path=hf_hub_download(repo_id=repo_id,repo_type='dataset',
            filename=prefix.rstrip('/')+'/'+name,revision=commit,token=tok)
        return Path(path).read_bytes()
    manifest=json.loads(fetch('archive_manifest_v421.json'))
    if manifest.get('prefix')!=prefix.rstrip('/'):raise ValueError('HF archive prefix mismatch')
    result=restore_verified_files(manifest,fetch,destination)
    return {**result, 'repository':repo_id,'revision':commit}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id',required=True)
    parser.add_argument('--prefix',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--revision',default='main')
    args=parser.parse_args()
    print(json.dumps(restore_huggingface(args.repo_id,args.prefix,args.output,revision=args.revision),indent=2))


if __name__=='__main__':main()
