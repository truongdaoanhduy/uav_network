from pathlib import Path
from difflib import unified_diff
import hashlib,json
ROOT=Path('/root/V413_P3_WORK_20261214')
BASES={
'V412_VERIFIED_TO_V413_P3_FIXES.diff':Path('/root/V412_P2_WORK_FINAL_20261213/source'),
'V410_TO_V413_CUMULATIVE_FULL_FIXES.diff':Path('/root/V410_E2E_REGRESSION_AUDIT_20261213/source')
}
new=ROOT/'source'
excl={'.git','__pycache__','.pytest_cache','.venv','venv','.mypy_cache','node_modules','wandb','runs','checkpoints','dist','build'}
def pyfiles(path):
    return {p.relative_to(path).as_posix():p for p in path.rglob('*.py') if not any(x in excl for x in p.relative_to(path).parts)}
new_files=pyfiles(new)
stats={}
for label,old in BASES.items():
    oldfiles=pyfiles(old)
    changes=[]
    buf=[]
    for key in sorted(set(oldfiles)|set(new_files)):
        before=oldfiles[key].read_text(encoding='utf-8-sig') if key in oldfiles else ''
        after=new_files[key].read_text(encoding='utf-8-sig') if key in new_files else ''
        if before!=after:
            changes.append(key)
            buf.extend(unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),
                fromfile='a/'+key if key in oldfiles else '/dev/null',
                tofile='b/'+key if key in new_files else '/dev/null',n=3))
    (ROOT/'patches'/label).write_text(''.join(buf))
    stats[label]=dict(changed_python_files=len(changes),patch_bytes=(ROOT/'patches'/label).stat().st_size,changed_list=changes)
(ROOT/'reports/V413_SOURCE_DIFF_SUMMARY.json').write_text(json.dumps(stats,indent=2)+'\n')
print('PATCH_SUMMARY',[(k,v['changed_python_files'],v['patch_bytes']) for k,v in stats.items()])
print('V411_DIFF',stats['V412_VERIFIED_TO_V413_P3_FIXES.diff']['changed_list'])
