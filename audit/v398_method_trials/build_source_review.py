"""Exact combined V396 -> V397/V398 source delta for fresh-context review."""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE_SHA='b8ba5ca4cde72266b2cf962f21761c237b628f94c5a0277cf7e9191b68ac0d40'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def code_path(name):
    p=Path(name)
    return p.suffix in ('.py','.toml','.yaml','.yml') or name=='requirements.txt' or name.startswith('requirements/')


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);a=p.parse_args()
    assert sha(a.baseline.read_bytes())==BASE_SHA
    with zipfile.ZipFile(a.baseline) as z:
        old={i.filename:z.read(i) for i in z.infolist() if not i.is_dir()}
    missing=[name for name in old if not (ROOT/name).is_file()]
    assert not missing,missing
    changed=sorted(name for name,b in old.items() if (ROOT/name).read_bytes()!=b)
    paths=[]
    for f in ROOT.rglob('*'):
        if not f.is_file():continue
        name=f.relative_to(ROOT).as_posix()
        if any(x in f.relative_to(ROOT).parts for x in ('__pycache__','before','research_sources')):continue
        if code_path(name) and (name not in old or name in changed):paths.append(name)
    paths.sort();patch=[];entries=[]
    for name in paths:
        before=old.get(name,b'');after=(ROOT/name).read_bytes()
        if name.endswith('.py'):ast.parse(after.decode(),filename=name)
        patch.extend(difflib.unified_diff(before.decode().splitlines(True),after.decode().splitlines(True),
                     fromfile='a/'+name if name in old else '/dev/null',tofile='b/'+name))
        entries.append({'path':name,'kind':'modified' if name in old else 'new',
                        'before_sha256':sha(before) if name in old else None,'after_sha256':sha(after),
                        'after_bytes':len(after)})
    pp=HERE/'SOURCE_CHANGES_V398.patch';pp.write_text(''.join(patch))
    out={'schema':'V398_COMBINED_SOURCE_DELTA_AGAINST_IMMUTABLE_V396',
         'baseline_archive_sha256':BASE_SHA,'original_file_entries':len(old),'missing_original_paths':missing,
         'code_files':entries,'patch':str(pp.relative_to(ROOT)),'patch_sha256':sha(pp.read_bytes()),
         'all_existing_content_changes_at_generation':changed,
         'scope':'Modified existing and new Python/TOML/YAML/requirements, excluding archived before and licensed research snapshots.',
         'reports_for_review':['START_HERE_V398_METHOD_TRIALS_VI.md','RELEASE_METADATA.json',
              'docs/v398_method_trials/BAO_CAO_THU_TUNG_PHUONG_PHAP_V398_VI.md',
              'docs/v398_method_trials/CLAIM_CHECK_V398_VI.md','docs/v398_method_trials/RESULT_TABLES_V398.md',
              'docs/v398_method_trials/REVIEW_FIX_V398_VI.md',
              'docs/v398_method_trials/INDEPENDENT_REVIEW_V398_ROUND1.md',
              'docs/v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md','docs/v397_root_cause/GPU_WORLD_STATUS_V397.md'],
         'scope_limit':'Does not assert all unchanged legacy source is correct. Source manifests are regenerated after review.'}
    (HERE/'SOURCE_CHANGES_V398.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'modified':sum(r['kind']=='modified' for r in entries),
                      'new':sum(r['kind']=='new' for r in entries),'patch_bytes':pp.stat().st_size,
                      'original_paths_preserved':len(old)}))


if __name__=='__main__':
    main()
