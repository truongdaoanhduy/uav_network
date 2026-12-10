#!/usr/bin/env python3
"""V384 full-source offline bundle from curated V383 base plus V384 checked code.

Preserve pinned UavNetSim original source and BOTH audit worklogs without
including model checkpoints/large trace artefacts. Standard-library only.
"""
from __future__ import annotations
import csv,hashlib,io,json,subprocess,sys,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OLD=Path('/home/aduy/Downloads/V383_FULL_SOURCE_CPU_EVIDENCE_20261210.zip')
OUT=Path('/home/aduy/Downloads/V384_FULL_SOURCE_CPU_EVIDENCE_20261210.zip')
POLD='V383_FULL_SOURCE_CPU_EVIDENCE_20261210/'
PNEW='V384_FULL_SOURCE_CPU_EVIDENCE_20261210/'
assert OLD.is_file()
sha=lambda b:hashlib.sha256(b).hexdigest()
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
entries={}
with zipfile.ZipFile(OLD,'r') as z:
    for oldname in z.namelist():
        if not oldname.startswith(POLD) or oldname.endswith('/'):
            continue
        rel=oldname[len(POLD):]
        if rel.startswith('SOURCE/'):
            part=rel[len('SOURCE/'):]
            current=ROOT/part
            entries[rel]=current.read_bytes() if current.is_file() else z.read(oldname)
        elif rel.startswith('CPU_EVIDENCE/'):
            entries['PRIOR_V383_'+rel]=z.read(oldname)
        elif rel.startswith('ORIGINAL_AUDIT/'):
            entries[rel]=z.read(oldname)
        elif rel=='EXCLUDED_ASSETS_NOTE.txt':
            entries[rel]=z.read(oldname)
for directory in ('docs/v384_cpu_reverification','tests'):
    for p in sorted((ROOT/directory).rglob('*')):
        if p.is_file() and p.suffix in ('.py','.csv','.json','.log','.md'):
            relative=p.relative_to(ROOT).as_posix()
            if directory=='tests' and not p.name.startswith('test_v384'):
                continue
            entries['SOURCE/'+relative]=p.read_bytes()
            if relative.startswith('docs/v384_cpu_reverification/CPU_EVIDENCE/'):
                entries['CPU_EVIDENCE/'+p.name]=p.read_bytes()
metadata={
 'project':'UAV Network V384 CPU audit continuation',
 'v382_baseline':'10403e81e139f701a79aff172b344faed553edb3',
 'v383_baseline':'a2b804ac563cccde7ddac66fec94ab354f71e75d',
 'v384_commit':commit,
 'uavnetsim_gitlink':'c2703f24eb58cdb557a5f67ded5c7b0368a964ed',
 'scope':'CPU RED/GREEN partial audit; not CUDA parity or full learning convergence',
 'historic_sha_tests':'20 original SHA-lock tests excluded as documented in 007_final_regression_command.json',
 'output_includes':'all curated V383 source (overlaid with V384), UavNetSim source, original V382 audit, old V383 evidence, V384 source/tests/evidence',
 'excluded':'checkpoints, weights, images, videos, unused heavy logs, .git, pycache',
}
# Offline Git provenance: only the pinned commit+trees and 18 borrowed blobs,
# not the 54 MiB full UavNetSim Git history. Source itself is already in SOURCE/.
sys.path.insert(0,str(ROOT))
from scripts.gpu.v309_uavnetsim_borrowed_contract import BORROWED_SOURCES,UPSTREAM_COMMIT
up=ROOT/'third_party/UavNetSim'
def rev(*args):
    return subprocess.check_output(['git','-C',str(up),'rev-parse',*args],text=True).strip()
oids={UPSTREAM_COMMIT,rev(f'{UPSTREAM_COMMIT}^{{tree}}')}
for rel in BORROWED_SOURCES:
    for i in range(1,len(rel.split('/'))):
        oids.add(rev(UPSTREAM_COMMIT+':'+('/'.join(rel.split('/')[:i]))))
    oids.add(rev(UPSTREAM_COMMIT+':'+rel))
pack=subprocess.run(['git','-C',str(up),'pack-objects','--stdout'],
    input=('\n'.join(sorted(oids))+'\n').encode(),capture_output=True,check=True).stdout
assert 0<len(pack)<2*1024*1024
entries['UPSTREAM_PIN_OBJECTS/UavNetSim_c2703f24_minimal.pack']=pack
entries['README_RESTORE_OFFLINE.md']=(
    "\n".join([
      '# V384 full-source ZIP: offline UavNetSim source pin',
      '',
      '1. Extract ZIP and open the SOURCE/ directory.',
      '2. Run: python docs/v384_cpu_reverification/restore_offline_uavnetsim_pin.py',
      '3. Run: python scripts/gpu/generate_v311_uavnetsim_source.py --check',
      '4. Run CPU tests with PYTHONPATH set to research/zhang_xue/src:SOURCE.',
      '5. Read docs/v384_cpu_reverification/README_V384_CPU_REMAINING.md',
      '',
      'The mini object pack proves the original c2703f24 Git commit and',
      'all 18 borrowed source blobs. It is not a complete Git history.',
      'The restoration script never overwrites existing Git metadata or source.',
    ])+"\n"
).encode()
entries['BUILD_INFO.json']=json.dumps(metadata,ensure_ascii=False,indent=2).encode()
manifest=io.StringIO();writer=csv.writer(manifest,delimiter='\t',lineterminator='\n')
writer.writerow(['sha256','bytes','archive_relative_path'])
for rel,b in sorted(entries.items()):writer.writerow([sha(b),len(b),rel])
entries['SHA256_MANIFEST.tsv']=manifest.getvalue().encode()
with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=False) as z:
    for rel,b in sorted(entries.items()):z.writestr(PNEW+rel,b)
with zipfile.ZipFile(OUT) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(entries)
    assert any('/SOURCE/third_party/UavNetSim/phy/channel.py' in x for x in z.namelist())
    assert any('/SOURCE/tests/test_v384_data_mule_topk.py' in x for x in z.namelist())
checksum=sha(OUT.read_bytes())
OUT.with_suffix(OUT.suffix+'.sha256').write_text(checksum+'  '+OUT.name+'\n')
assert OUT.stat().st_size<45*1024*1024,OUT.stat().st_size
print(json.dumps({'path':str(OUT),'bytes':OUT.stat().st_size,'sha256':checksum,'files':len(entries)},indent=2))
