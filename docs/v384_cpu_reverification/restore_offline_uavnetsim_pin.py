#!/usr/bin/env python3
"""Restore verifiable UavNetSim Git provenance inside a ZIP-extracted source tree.

No network, no history checkout, no source-file overwrite. The 39 KiB pack has
only the pinned commit/tree and original source blobs used by the lock check.
Git history outside those 18 borrowed sources is intentionally incomplete.
If a real Git checkout already exists, never modify it.
"""
from __future__ import annotations
import argparse,subprocess,sys
from pathlib import Path

PIN='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'

def checked(args,**kwargs):
    p=subprocess.run(args,capture_output=True,**kwargs)
    if p.returncode:
        raise RuntimeError(f'Command failed: {args}: {p.stderr.decode(errors="replace")[-500:]}')
    return p.stdout.decode(errors='replace').strip()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--object-pack',type=Path,default=None)
    opts=parser.parse_args()
    source=opts.source_root.resolve()
    sub=source/'third_party'/'UavNetSim'
    if not sub.is_dir():
        raise RuntimeError(f'Expected full source checkout in {sub}')
    if (sub/'.git').exists():
        got=checked(['git','-C',str(sub),'rev-parse','HEAD'])
        if got!=PIN:raise RuntimeError(f'Existing checkout {got} != pin {PIN}; refusing to mutate it')
        print(f'EXISTING_UPSTREAM_PIN_VERIFIED {got}')
        return
    pack=opts.object_pack or source.parent/'UPSTREAM_PIN_OBJECTS'/'UavNetSim_c2703f24_minimal.pack'
    if not pack.is_file():raise RuntimeError(f'Missing offline object pack: {pack}')
    # No existing Git metadata and no source edits allowed; keep restored tree.
    checked(['git','init','-q',str(sub)])
    checked(['git','-C',str(sub),'index-pack','--stdin'],input=pack.read_bytes())
    checked(['git','-C',str(sub),'update-ref','refs/heads/v384-pinned',PIN])
    checked(['git','-C',str(sub),'symbolic-ref','HEAD','refs/heads/v384-pinned'])
    got=checked(['git','-C',str(sub),'rev-parse','HEAD'])
    assert got==PIN
    for rel in ('utils/config.py','phy/a2a.py','mac/csma_ca.py','routing/dsdv/dsdv.py'):
        encoded=subprocess.run(['git','-C',str(sub),'show',f'{PIN}:{rel}'],capture_output=True,check=True).stdout
        if encoded!=(sub/rel).read_bytes():
            raise RuntimeError(f'Pin source mismatch: {rel}')
    print(f'OFFLINE_UPSTREAM_PIN_RESTORED {PIN}')

if __name__=='__main__':main()
