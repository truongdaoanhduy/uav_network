#!/usr/bin/env python3
"""V138 optional audited HF model checkpoint uploader, never auto-uploaded.

Logs remain in HF dataset. Actual model-only or resumable checkpoints
may be independently saved to HF model repo after operator chooses files.
Requires HF_TOKEN and --execute for any network write.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(2<<20),b''):h.update(block)
 return h.hexdigest()

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--repo',default='duy95/uav-search-checkpoints')
 p.add_argument('--prefix',required=True)
 p.add_argument('--checkpoint',type=Path,required=True,action='append')
 p.add_argument('--manifest',required=True,type=Path)
 p.add_argument('--expect-private',action='store_true')
 p.add_argument('--execute',action='store_true')
 a=p.parse_args(argv)
 if not re.fullmatch(r'[\w.-]+/[\w.-]+',a.repo):
  p.error('invalid repo_id')
 if (not a.prefix.startswith('runs/') or
     any(s in ('','..','.') for s in a.prefix.split('/')) or
     re.search(r'[^A-Za-z0-9_./-]',a.prefix)):
  p.error('invalid repo prefix')
 files=[]
 for f in a.checkpoint:
  if not f.is_file() or f.is_symlink() or f.suffix!='.pt':
   p.error('not an existing regular .pt checkpoint')
  if any(x['name']==f.name for x in files):
   p.error('duplicate model checkpoint filename')
  files.append({'name':f.name,'size':f.stat().st_size,'sha256':sha(f),
    'local_path':str(f.resolve()),'hf_path':a.prefix+'/checkpoints/'+f.name,
    'remote_verified':False})
 out={'schema':'V138_MODEL_CKPT_MANIFEST_V1','repo_id':a.repo,'repo_type':'model',
      'prefix':a.prefix,'expected_private':a.expect_private,
      'executed':bool(a.execute),'entries':files}
 if a.execute:
  if not os.environ.get('HF_TOKEN'):
   p.error('HF_TOKEN missing on compute host')
  from huggingface_hub import HfApi,hf_hub_download
  from tempfile import TemporaryDirectory
  api=HfApi(token=os.environ['HF_TOKEN'])
  info=api.repo_info(repo_id=a.repo,repo_type='model')
  if bool(info.private)!=a.expect_private:
   p.error('model repo private/public visibility mismatch')
  for item in files:
   commit=api.upload_file(path_or_fileobj=item['local_path'],
      path_in_repo=item['hf_path'],repo_id=a.repo,repo_type='model',
      commit_message='V138 checkpoint '+a.prefix+' '+item['name'])
   with TemporaryDirectory() as folder:
    f=hf_hub_download(repo_id=a.repo,repo_type='model',
      filename=item['hf_path'],revision=commit.oid,
      token=os.environ['HF_TOKEN'],local_dir=folder,force_download=True)
    if sha(f)!=item['sha256'] or Path(f).stat().st_size!=item['size']:
     raise IOError('readback SHA/bytes mismatch, not verified')
   item['remote_verified']=True
   item['revision']=commit.oid
 a.manifest.parent.mkdir(parents=True,exist_ok=True)
 a.manifest.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({'repo_id':a.repo,'executed':a.execute,
    'entries':len(files),'verified':sum(x['remote_verified'] for x in files),
    'manifest':str(a.manifest)},ensure_ascii=False))
 return 0

if __name__=='__main__':raise SystemExit(main())
