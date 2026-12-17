"""Build a canonical Val bank in an exiting process, then load verified host tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL,case_seeds


def _key(seed,size,protocol,device,horizon,evaluator_digest,contact_rule="v420"):
    return dict(seed=seed,size=size,protocol=protocol,device=str(device),horizon=horizon,
                evaluator_digest=evaluator_digest,contact_rule=contact_rule)


def _digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def obtain_case_snapshot(*,directory,seed,size,protocol,device,horizon,evaluator_digest,contact_rule="v420"):
    from baselines_clean.v419_actor_bank import sha256_file
    key=_key(seed,size,protocol,device,horizon,evaluator_digest,contact_rule)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/('cases_'+_digest(key)[:20]+'.pt');receipt=path.with_suffix('.json')
    if not path.exists() and not receipt.exists():
        command=[sys.executable,'-m','scripts.eval_pool4000.case_bank_v421',
            '--output',str(path),'--seed',str(seed),'--size',str(size),'--device',str(device),
            '--horizon',str(horizon),'--protocol',protocol or 'legacy_v420',
            '--evaluator-digest',evaluator_digest,'--contact-rule',contact_rule]
        with path.with_suffix('.log').open('w') as log:
            subprocess.run(command,cwd=Path(__file__).resolve().parents[2],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    if not path.is_file() or not receipt.is_file():
        raise ValueError('Incomplete host seed-bank cache; preserve evidence and rebuild in a new directory')
    saved=json.loads(receipt.read_text())
    if saved.get('key')!=key or saved.get('sha256')!=sha256_file(path):
        raise ValueError('Host seed-bank checksum/SHA256 or provenance mismatch')
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('builder_pid')!=saved.get('builder_pid'):
        raise ValueError('Host seed-bank builder identity mismatch')
    return data


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--seed',required=True,type=int)
    p.add_argument('--size',required=True,type=int);p.add_argument('--device',required=True)
    p.add_argument('--horizon',required=True,type=int);p.add_argument('--protocol',required=True)
    p.add_argument('--evaluator-digest',required=True)
    p.add_argument('--contact-rule',choices=('v420','v421_closed'),default='v420');a=p.parse_args(argv)
    if a.size<1 or a.horizon<1 or not 0<=a.seed<2**31:raise ValueError('Invalid canonical bank dimensions')
    protocol=None if a.protocol=='legacy_v420' else a.protocol
    if protocol not in (None,PROTOCOL):raise ValueError('Unknown canonical bank protocol')
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    if evaluation_source_digest()!=a.evaluator_digest:raise ValueError('Canonical bank evaluator digest changed')
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32,_atomic_torch_save
    from baselines_clean.runtime_guards_v421 import make_env_v421
    from baselines_clean.v419_actor_bank import sha256_file,_atomic_json
    from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
    from scripts.eval_pool4000.bank_transfer_v421 import capture_bank_snapshot
    if a.output.exists() or a.output.with_suffix('.json').exists():
        raise FileExistsError('Refuse to overwrite a canonical case bank')
    configure_strict_fp32();device=torch.device(a.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    def make(n):
        return make_env_v421(use_warp=True,num_envs=n,obs_dim=91,cont_dim=5,disc_dim=8,
            horizon=a.horizon,device=device,seed=a.seed,reward_mode='auto',strict_host_checks=False,contact_rule=a.contact_rule)
    bank=make(a.size);identity=None
    if protocol==PROTOCOL:
        reference=make(1)
        identity=prepare_independent_seed_bank(bank,reference,case_seeds(a.seed,a.size))
    else:bank.reset(seed=a.seed)
    data=capture_bank_snapshot(bank,identity=identity);data['builder_pid']=os.getpid()
    _atomic_torch_save(data,a.output)
    _atomic_json(a.output.with_suffix('.json'),dict(
        key=_key(a.seed,a.size,protocol,device,a.horizon,a.evaluator_digest,a.contact_rule),
        builder_pid=os.getpid(),sha256=sha256_file(a.output),gpu_process_exits_after_build=True))
    print(json.dumps(dict(builder_pid=os.getpid(),cohort_size=a.size,protocol=protocol)),flush=True)
    return 0


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    sys.path[:0]=[str(root),str(root/'research/zhang_xue/src'),str(root/'baselines/matd3_masac/src')]
    raise SystemExit(main())
