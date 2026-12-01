"""Switch the six PRIMARY TRAINING plots in the user's EXISTING W&B workspace.

Requires a run that ACTUALLY logged V190 train/window<N> metrics. Never creates
values or changes EVAL, TEST, the Runs Table, any run, or raw stored metrics.
Dry-run by default. --apply backs up and updates only six chart configs.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import wandb
from wandb_workspaces._graphql import execute_graphql

ENTITY='truongdaoanhduy-uit'
PROJECT='uav_search_target'
VIEW_NAME='nw-nwusertruongdaoanhduy-w'
TITLE="Truongdaoanhduy's workspace"

CORE=(
    ('return_mean','Episode return'),
    ('local_target_discovery_pct_mean','Target discovery (%)'),
    ('gcs_delivery_pct_mean','GCS delivery (%)'),
    ('team_coverage_pct_mean','Map coverage (%)'),
    ('full15_success_mean','Full15 success (fraction 0-1)'),
    ('safety_failed_mean','Safety failure (fraction 0-1)'),
)
READ='''query View($e:String,$p:String,$t:String,$u:String){project(name:$p,entityName:$e){allViews(viewType:$t,userName:$u){edges{node{id name displayName spec}}}}}'''
WRITE='''mutation UpdateView($id:ID,$entityName:String,$projectName:String,$type:String,$name:String,$displayName:String,$spec:String){upsertView(input:{id:$id,entityName:$entityName,projectName:$projectName,type:$type,name:$name,displayName:$displayName,spec:$spec,createdUsing:WANDB_SDK}){view{id name} inserted}}'''


def required_metrics(window:int)->list[str]:
    if type(window) is not int or window<1 or window>100000:
        raise ValueError('Positive window size required')
    return [f'train/window{window}/{k}' for k,_ in CORE]


def change_spec(original:dict,*,window:int,run_id:str)->dict:
    edited=copy.deepcopy(original)
    bank=edited['section']['panelBankConfig']
    if len(bank['sections'])<3 or not all(bank['sections'][i]['name'].startswith(name)
                                        for i,name in enumerate(('TRAINING','EVAL','TEST'))):
        raise ValueError('Missing named TRAINING/EVAL/TEST sections in original workspace')
    panels=bank['sections'][0]['panels']
    if len(panels)<6:raise ValueError('Not enough primary training plots')
    for i,(suffix,title) in enumerate(CORE):
        panel=panels[i]
        if panel.get('viewType')!='Run History Line Plot':
            raise ValueError('Training panel has unexpected type at '+str(i))
        metric=f'train/window{window}/{suffix}'
        panel['config'].update({
            'chartTitle':f'{title} (window {window})',
            'metrics':[metric],
            'xAxis':'time/train_episodes',
            'xAxisTitle':'Training episode',
            'yAxisTitle':title,
            'smoothingType':'average',
            'smoothingWeight':21,
            'showOriginalAfterSmoothing':False,
            'groupArea':'none',
            'limit':1,
            'overrideLineWidths':{f'{run_id}:{metric}':1.6},
        })
    unaffected=copy.deepcopy(edited)
    unaffected['section']['panelBankConfig']['sections'][0]['panels'][:6]=copy.deepcopy(
        original['section']['panelBankConfig']['sections'][0]['panels'][:6])
    if unaffected!=original:raise AssertionError('Modified unrelated user workspace data')
    return edited


def fetch(api):
    data=execute_graphql(api,READ,dict(e=ENTITY,p=PROJECT,t='project-view',u='truongdaoanhduy'))
    views=[r['node'] for r in data['project']['allViews']['edges']]
    matched=[v for v in views if v['name']==VIEW_NAME and v['displayName']==TITLE]
    if len(matched)!=1:raise ValueError('Original Personal Workspace unavailable or ambiguous')
    return matched[0]


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--window',type=int,choices=(32,64,128),required=True)
    parser.add_argument('--apply',action='store_true',help='Update the original Personal Workspace, back up first')
    args=parser.parse_args(argv)
    api=wandb.Api(timeout=20)
    run=api.run(f'{ENTITY}/{PROJECT}/{args.run_id}')
    required=required_metrics(args.window)
    keys=set(run.history_keys.get('keys',{})) | set(run.summary.keys())
    missing=[k for k in required if k not in keys]
    if missing:raise ValueError('Cannot select window without actual W&B metric: '+', '.join(missing))
    view=fetch(api)
    src=json.loads(view['spec'])
    dst=change_spec(src,window=args.window,run_id=args.run_id)
    print('DRY_RUN_OK',args.run_id,'window',args.window,'metrics',required)
    if not args.apply:return
    backup=Path('/home/aduy/Downloads')/('WANDB_PERSONAL_BEFORE_V190_WINDOW_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    backup.write_text(json.dumps({'id':view['id'],'spec':src},indent=2,ensure_ascii=False)+'\n')
    backup.chmod(0o600)
    current=fetch(api)
    if current['id']!=view['id'] or json.loads(current['spec'])!=src:
        raise RuntimeError('Workspace changed while editing; abort')
    response=execute_graphql(api,WRITE,dict(id=view['id'],entityName=ENTITY,projectName=PROJECT,
        type='project-view',name=view['name'],displayName=view['displayName'],
        spec=json.dumps(dst,ensure_ascii=False,separators=(',',':'))))['upsertView']
    if response.get('inserted') or response['view']['id']!=view['id']:
        raise RuntimeError('W&B returned wrong workspace identity')
    verified=json.loads(fetch(api)['spec'])
    if verified!=dst:raise RuntimeError('W&B failed to persist exact change')
    print('APPLIED_AND_VERIFIED',args.window,'backup',backup)


if __name__=='__main__':main()
