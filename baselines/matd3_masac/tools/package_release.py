"""Deterministic focused-code/log archive; preserves external World and checkpoints."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

TOP='MATD3_ACTIVATION_OBSNORM_SEED44_20261212'
EXCLUDED={'reference/root/original_MATD3_TF1.py','reference/root/original_MATD3_README.md'}
ROOT_FILES=['README_CPU_VI.md','REPORT_ACTIVATION_OBSNORM_VI.md','SOURCE_MAP.md',
            'THIRD_PARTY_NOTICES.md','RELEASE_METADATA.json','SOURCE_SNAPSHOT_INDEX.json',
            'BASELINE_PROVENANCE.json','EXPERIMENT_PLAN.json','FOLLOWUP_PLAN.json',
            'requirements.txt','requirements-world-cpu.txt','requirements-plots.txt','pyproject.toml']
FOLDERS=['src','tests','tools','configs','data','reference','research','figures','source_history','evidence']


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    paths={root/name for name in ROOT_FILES}
    for folder in FOLDERS:
        paths.update(f for f in (root/folder).rglob('*') if f.is_file())
    payload={}
    for f in sorted(paths):
        rel=f.relative_to(root).as_posix()
        if rel in EXCLUDED or '__pycache__' in f.parts or f.suffix in ('.pyc','.pt'):
            continue
        if f.is_symlink():raise ValueError('Symlink is not an archive source: '+rel)
        payload[rel]=f.read_bytes()
    manifest={rel:{'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
              for rel,data in sorted(payload.items())}
    manifest_bytes=(json.dumps(dict(schema=1,package=TOP,files=manifest),indent=2,sort_keys=True)+'\n').encode()
    payload['MANIFEST.json']=manifest_bytes
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel,data in sorted(payload.items()):
            info=zipfile.ZipInfo(TOP+'/'+rel,date_time=(2026,12,12,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.create_system=3;info.external_attr=0o100644<<16
            z.writestr(info,data,compresslevel=6)
    with zipfile.ZipFile(a.out) as z:
        if z.testzip() is not None:raise ValueError('CRC verification failed')
        for rel,info in manifest.items():
            data=z.read(TOP+'/'+rel)
            if hashlib.sha256(data).hexdigest()!=info['sha256']:raise ValueError('Hash mismatch: '+rel)
            if rel.startswith(('src/','tests/','tools/')) and rel.endswith('.py'):
                ast.parse(data,filename=rel)
        assert not any(TOP+'/'+name in z.namelist() for name in EXCLUDED)
    digest=hashlib.sha256(a.out.read_bytes()).hexdigest()
    with Path(str(a.out)+'.sha256').open('x') as f:f.write(digest+'  '+a.out.name+'\n')
    receipt=dict(zip=str(a.out.resolve()),sha256=digest,bytes=a.out.stat().st_size,
                 files=len(payload),all_crc_and_member_sha256_verified=True,
                 owned_python_syntax_verified=True,unlicensed_reference_sources_excluded=True,
                 checkpoint_policy='full learner weights retained on Sandbox; location/hash manifest included',
                 external_world_policy='V399R1 World source supplied separately; no changes in this package')
    with Path(str(a.out)+'.receipt.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
