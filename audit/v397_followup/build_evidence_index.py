"""Build a reviewable index from raw files; never promote historical claims.

Run after downloading the complete V397 CPU/GPU evidence. The issue table
distinguishes a matching named regression from a scientific closure proof.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


def experiments():
    rows=[]
    for p in sorted((HERE/'evidence').rglob('*.json')):
        try:d=json.loads(p.read_text())
        except (ValueError,UnicodeError):continue
        if not isinstance(d,dict) or not d.get('trajectory') or 'effective_learner_config' not in d:continue
        t=d['trajectory'];last=t[-1];a=d['args'];c=d['effective_learner_config']
        row=dict(case=p.stem,evidence=p.relative_to(HERE).as_posix(),sha256=sha(p),
            schema=d['schema'],mode=a['mode'],device=d['device'],world_device=d.get('world_device'),
            gpu_learner=d['gpu_learner'],gpu_world=d['gpu_world'],strict_fp32=d['strict_fp32'],
            seed=a['seed'],updates=last['update'],measurement_interval=a['every'],
            batch_size=a['batch'],reward_scale=a.get('reward_scale',1.0),
            actor_lr=c['actor_lr'],critic_lr=c['critic_lr'],
            pre_tanh_l2_weight=c['pre_tanh_l2_weight'],feature_norm=c['actor_feature_norm'],
            batch_norm=d.get('trial_configuration',{}).get('placement','off'),
            torchrl_safe_tanh=d.get('causal_overrides',{}).get('torchrl_safe_tanh',False),
            counterfactual_actor=c.get('counterfactual_actor',False),
            replay_transitions=d.get('transitions'),
            saturation_population=('all supplied fixed replay observations' if a['mode']=='offline'
                                   else 'sampled training replay minibatches; not every update'),
            final_saturation_pct=last['tanh099_pct_active'],
            sampled_peak_saturation_pct=max(x['tanh099_pct_active'] for x in t if x['tanh099_pct_active'] is not None),
            final_max_abs_z=last['abs_z_max'],final_mean_tanh_derivative=last['derivative_mean_active'],
            final_feature_norm_mean=last['penultimate_feature_norm']['mean'],
            last_training_minibatch_saturation=last.get('last_training_minibatch_tanh099_pct_active'),
            dataset_sha256=d.get('dataset_sha256'),
            base_matd3_sha256=d.get('base_matd3_sha256',d['matd3_sha256']),
            implementation_sha256=d.get('causal_probe_sha256',
                d.get('batch_norm_trial_sha256',d['matd3_sha256'])),
            wall_s=d['wall_s'],peak_cuda_allocated_mib=d.get('peak_cuda_allocated_mib'),
            convergence_proven=d['convergence_proven'])
        for key,value in last.get('critic_comparison',{}).items():
            if isinstance(value,(str,int,float,bool,type(None))):row['critic_comparison_'+key]=value
        for key,value in last.get('gradient_pressure',{}).items():
            if isinstance(value,(str,int,float,bool,type(None))):row['gradient_pressure_'+key]=value
        summary=d.get('run_summary',{}).get('last_eval',{})
        for key,value in summary.items():
            if key.startswith('eval_') and isinstance(value,(str,int,float,bool,type(None))):row[key]=value
        rows.append(row)
    write_json('EXPERIMENTS_V397.json',rows)
    if rows:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (HERE/'EXPERIMENTS_V397.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
    return rows


def test_index():
    files=[];latest={}
    # Inventory is the starting point; subsequent focused executions override
    # only their exact node identities. Logs remain separate and unmodified.
    priorities={'FULL_CPU_INVENTORY.xml':0,'FINAL_CPU_GATE.xml':1,
                'CPU_INITIAL_FAILURES_RECHECK.xml':3,'FINAL_CPU_GATE_V397.xml':4}
    paths=sorted((HERE/'evidence').rglob('*.xml'),key=lambda p:(priorities.get(p.name,2),str(p)))
    for p in paths:
        tree=ET.parse(p)
        suites=list(tree.getroot().iter('testsuite'))
        log=p.with_suffix('.log')
        summaries=[]
        if log.exists():
            summaries=[line.strip('= ') for line in log.read_text(errors='replace').splitlines()
                if re.search(r'\d+ (?:passed|failed|skipped)',line) and ' in ' in line]
        files.append({'file':p.relative_to(HERE).as_posix(),'sha256':sha(p),
            'suite_attributes':[s.attrib for s in suites],'pytest_summary':summaries[-1:]})
        if 'gpu' in p.relative_to(HERE).parts:continue
        if any(x in p.name for x in ('RED_','FAIL_','FIRST_FAILURE','SURVEY')):continue
        for case in tree.iter('testcase'):
            key=case.get('classname','')+'::'+case.get('name','')
            failed=case.find('failure');error=case.find('error');skip=case.find('skipped')
            outcome='failed' if failed is not None else 'error' if error is not None else 'skipped' if skip is not None else 'passed'
            latest[key]={'test':key,'outcome':outcome,'evidence':p.relative_to(HERE).as_posix()}
    write_json('TEST_EXECUTIONS_V397.json',files)
    return latest


def historical_records(latest):
    records=[]
    sources=[('domain','audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json'),
             ('track1','audit/track1/TRACK1_21_STATUS_AFTER_CPU.json'),
             ('track2','audit/track2/TRACK2_31_STATUS_AFTER_CPU.json')]
    direct={}
    for value in latest.values():
        for match in re.finditer(r'(?:^|_)d([1-5])_(\d{2}(?:_\d{2})*)(?:_|$)',value['test'].split('::')[-1]):
            for num in match[2].split('_'):
                direct.setdefault(f'D{match[1]}-{num}',[]).append(value)
    unique_evidence={}
    for group,name in sources:
        for original in json.loads((ROOT/name).read_text()):
            ident=original.get('bug_id',original.get('id'))
            paths=original.get('evidence_paths',original.get('evidence',original.get('evidence_files',[])))
            checked=[]
            for item in paths:
                p=ROOT/item
                entry={'path':item,'exists':p.is_file(),'sha256':sha(p) if p.is_file() else None}
                unique_evidence[item]=entry;checked.append(entry)
            tests=direct.get(ident,[])
            note=('Matching named regression cases are listed with their actual outcomes. '
                  'A passing bounded CPU test does not close GPU, scale, legacy or scientific-parity limitations.') if tests else (
                  'No one-to-one issue ID in current test names. Historical evidence is preserved and checked for availability; '
                  'this row is not claimed to be independently re-proved or fully closed in V397.')
            records.append({'record_key':f'{group}:{ident}','issue_id':ident,'source_record':name,
                'original_record_unmodified':original,'historical_evidence_checked':checked,
                'v397_named_regression_cases':tests,'v397_adjudication_note':note,
                'blanket_closure_claimed':False})
    assert len(records)==163
    assert len({r['issue_id'] for r in records})==142
    write_json('AUDIT_RECORDS_163_RECHECK_V397.json',records)
    write_json('HISTORICAL_EVIDENCE_AVAILABILITY_V397.json',{
        'record_count':len(records),'unique_issue_ids':142,'unique_evidence_paths':len(unique_evidence),
        'missing':[x for x in unique_evidence.values() if not x['exists']],
        'issues_with_named_current_tests':sorted(direct),'files':list(unique_evidence.values()),
        'limitation':'Availability and hashes are provenance evidence, not scientific correctness proofs.'})
    with (HERE/'ISSUES_142_V397.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['issue_id','historical_states','v397_named_tests','v397_passed','v397_failed','note'])
        for ident in sorted({r['issue_id'] for r in records}):
            group=[r for r in records if r['issue_id']==ident]
            states=[]
            for r in group:
                o=r['original_record_unmodified'];states.append(o.get('normalized_status',o.get('state',o.get('status',''))))
            tests=direct.get(ident,[])
            writer.writerow([ident,' | '.join(states),len(tests),sum(x['outcome']=='passed' for x in tests),
                sum(x['outcome'] in ('failed','error') for x in tests),group[0]['v397_adjudication_note']])


def main():
    rows=experiments();latest=test_index();historical_records(latest)
    print(json.dumps({'experiments':len(rows),'indexed_test_identities':len(latest),'historical_records':163,'unique_issues':142}))


if __name__=='__main__':main()
