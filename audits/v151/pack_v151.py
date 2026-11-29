#!/usr/bin/env python3
"""Package the clean full-source V151 pilot with auditable hashes and logs."""
from pathlib import Path
import argparse, hashlib, json, re, zipfile

def sha(b): return hashlib.sha256(b).hexdigest()
def pack(root, destination):
    root=Path(root).resolve()
    destination=Path(destination).resolve()
    skip={".git",".venv","__pycache__",".pytest_cache",".mypy_cache"}
    found=[];security=[]
    checks={
      "github_token":rb"gh[pousr]_[A-Za-z0-9]{25,}",
      "hf_token":rb"hf_[A-Za-z0-9]{30,}",
      "openai_token":rb"sk-[A-Za-z0-9_-]{35,}",
      "private_key":rb"-----BEGIN (?:OPENSSH|RSA|EC|DSA|PRIVATE) PRIVATE KEY-----"
    }
    for p in sorted(root.rglob("*")):
        rel=p.relative_to(root).as_posix()
        if any(item in skip for item in p.relative_to(root).parts):
            continue
        if not p.is_file() or rel=="ARCHIVE_SHA256_MANIFEST.json":
            continue
        binary=p.read_bytes()
        for name, pattern in checks.items():
            if re.search(pattern,binary):security.append({"file":rel,"secret_type":name})
        found.append((rel,binary))
    if security:raise RuntimeError("Potential secrets detected; will not package "+repr(security))
    srcfiles=[key for key,_ in found if key.startswith("source/")]
    if len(srcfiles)!=531:raise ValueError(f"Expected 531 full source files but saw {len(srcfiles)}")
    pre="UAV_V151_EP20K_STEP1000_BENCHMARL_WANDB_HF_FULL_SOURCE_20261129/"
    manifest={"version":"V151","source_files":len(srcfiles),
              "files":{k:{"bytes":len(b),"sha256":sha(b)} for k,b in found}}
    manifest_bytes=json.dumps(manifest,indent=2,ensure_ascii=False).encode("utf-8")
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for key,data in found:
            z.writestr(pre+key,data)
        z.writestr(pre+"ARCHIVE_SHA256_MANIFEST.json",manifest_bytes)
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        alg=z.read(pre+"source/uav_network/algorithms/baselines/canonical_continuous.py")
        env=z.read(pre+"source/research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml")
        assert sha(alg)=="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
        assert sha(env)=="3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5"
        assert b"15 passed" in z.read(pre+"reports/v151_unit_tests.log")
        assert b"V151" in z.read(pre+"README_START_HERE_VI.md")
        assert len([n for n in z.namelist() if n.startswith(pre+"source/")])==531
    return {"archive":str(destination),"archive_bytes":destination.stat().st_size,
            "archive_sha256":sha(destination.read_bytes()),
            "files":len(found)+1,"source_files":531,"crc_verified":True,
            "frozen_scenario_sha256":sha(env),"canonical_algorithm_sha256":sha(alg)}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);args=p.parse_args()
    print(json.dumps(pack(args.root,args.out),indent=2))
