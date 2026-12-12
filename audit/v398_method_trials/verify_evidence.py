"""Validate provenance, complete receipts, bounds and sequential trial timing."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    index=json.loads((HERE/'EXPERIMENTS_V398.json').read_text())
    matches={}
    for p in ROOT.rglob('*'):
        if p.is_file() and p.suffix in ('.py','.npz') and '__pycache__' not in p.parts:
            matches.setdefault(sha(p),[]).append(str(p.relative_to(ROOT)))
    intervals=[];refs=[];bounds=[]
    for row in index['experiments']:
        p=ROOT/row['source'];d=json.loads(p.read_text())
        assert sha(p)==row['sha256'],p
        rpath=p.with_name(p.stem+'_RECEIPT.json')
        assert rpath.is_file(),rpath
        r=json.loads(rpath.read_text())
        assert r['exit_code']==0 and not r['timed_out'],rpath
        assert sha(p)==r['result_sha256'],p
        assert sha(p.with_suffix('.log'))==r['log_sha256'],p
        assert r['launcher_sha256'] in matches,rpath
        assert d['strict_fp32'] and not d['convergence_proven'] and not d['production_default_changed'],p
        assert not d['zero_sync_claim'],p
        for name,value in d['sources_sha256'].items():
            assert value in matches,(p,name,value)
            refs.append({'result':str(p.relative_to(ROOT)),'source_name':name,
                         'sha256':value,'matching_files':matches[value]})
        if not d['online_training']:
            assert d['all_parameters_fp32'],p
            assert d['dataset_sha256'] in matches,p
            assert d['transitions']==512,p
        for t in d['trajectory']:
            assert t['finite'],p
            assert t['critic_updates']<=d['trajectory'][-1]['critic_updates'],p
        if d['method']['family']=='fast' and d['method']['head_radius'] and d['method']['head_bias_aware']:
            radius=d['method']['head_radius']
            for t in d['trajectory']:
                assert t['feature_norm_max']<=1.000002,p
                assert max(t['continuous_head_weight_plus_bias_bound'])<=radius+3e-6,p
                assert t['raw_abs_max']<=radius+1e-5,p
                assert t['sat99_pct']==0,p
            bounds.append(str(p.relative_to(ROOT)))
        intervals.append((datetime.fromisoformat(r['started_at_utc']),
                          datetime.fromisoformat(r['completed_at_utc']),str(p.relative_to(ROOT))))
    intervals.sort()
    overlaps=[]
    for a,b in zip(intervals,intervals[1:]):
        if b[0]<a[1]:
            overlaps.append({'earlier':a[2],'later':b[2],'overlap_seconds':(a[1]-b[0]).total_seconds()})
    assert not overlaps,overlaps
    links=[]
    docs=[ROOT/'START_HERE_V398_METHOD_TRIALS_VI.md',*(ROOT/'docs/v398_method_trials').glob('*.md')]
    for doc in docs:
        if not doc.exists():
            raise FileNotFoundError(doc)
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith(('http:','https:','#','sandbox:')):
                continue
            resolved=(doc.parent/target.split('#',1)[0]).resolve()
            assert resolved.is_relative_to(ROOT.resolve()) and resolved.is_file(),(doc,target)
            links.append({'document':str(doc.relative_to(ROOT)),'target':target})
    report={'schema':'V398_BUNDLED_EVIDENCE_VERIFICATION','passed':True,
            'completed_trials':len(intervals),'source_hash_references':len(refs),
            'unique_source_hashes':len({r['sha256'] for r in refs}),
            'sequential_receipt_timeline_no_overlap':True,
            'bias_aware_bound_checks':bounds,'links_checked':len(links),
            'source_matches':refs,'local_links':links,
            'limitations':['Receipt timing checks rely on recorded host UTC clocks.',
                           'No claim of convergence, statistical superiority or correctness of all legacy code.']}
    (HERE/'BUNDLED_EVIDENCE_VERIFICATION_V398.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_matches','local_links','bias_aware_bound_checks')}))


if __name__=='__main__':
    main()
