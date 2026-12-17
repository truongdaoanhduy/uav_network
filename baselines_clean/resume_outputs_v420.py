"""Continue finalized runs in a new directory while preserving published history."""
import json
import shutil
from pathlib import Path
from uuid import uuid4
from baselines_clean.v419_actor_bank import read_bank,_atomic_json,sha256_file


def prepare_resume_outputs_v420(args,checkpoint,step):
    if args.checkpoint_dir is None:return
    source=Path(checkpoint).resolve().parent
    destination=Path(args.checkpoint_dir).resolve()
    actor_manifest=source/'actor_bank/manifest.json'
    bank=read_bank(source/'actor_bank',require_complete=False) if actor_manifest.exists() else None
    if destination==source:
        if bank is None or not bank['complete']:return
        destination=source.with_name(source.name+f'.resume_step{step:08d}_'+uuid4().hex[:8])
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Resume output fork must be empty; finalized source history is immutable')
    previous=[]
    if bank is not None:
        stride=int(bank['stride'])
        previous=[r for r in bank['snapshots'] if r['vector_step']<=step and r['vector_step']%stride==0]
        if [r['vector_step'] for r in previous]!=list(range(0,step+1,stride)):
            raise ValueError('Resume source missing required periodic actors')
    destination.mkdir(parents=True,exist_ok=True)
    # Copy only known training journals, never credential files or model caches.
    for pattern in ('fig10_training_*.jsonl','train_metrics*.jsonl','train_diagnostics*.jsonl','training_diagnostics.jsonl'):
        paths = {path for path in source.glob(pattern) if path.is_file()}
        # Rotation can leave only the indexed compressed history on disk.
        paths.update(folder.with_name(folder.name[:-len('.shards')])
                     for folder in source.glob(pattern + '.shards') if folder.is_dir())
        for path in sorted(paths):
            if path.is_file():shutil.copyfile(path,destination/path.name)
            shards=path.with_name(path.name+'.shards')
            if shards.is_dir():shutil.copytree(shards,destination/shards.name)
    if bank is not None:
        target=destination/'actor_bank';target.mkdir()
        for record in previous:
            path=source/'actor_bank'/record['file']
            shutil.copyfile(path,target/path.name)
        _atomic_json(target/'manifest.json',{**bank,'snapshots':previous,'complete':False,'final_step':None})
    _atomic_json(destination/'RESUME_LINEAGE.json',dict(schema='V420_RESUME_OUTPUT_FORK_1',
        source_run=str(source),checkpoint=str(Path(checkpoint).resolve()),
        checkpoint_sha256=sha256_file(checkpoint),checkpoint_step=int(step),
        source_finalized=bool(bank and bank['complete'])))
    args.checkpoint_dir=destination
    print(f'[RESUME OUTPUT] Preserved prior history; continuing in {destination}',flush=True)
