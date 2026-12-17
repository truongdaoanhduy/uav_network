"""Freeze child-process inputs and validate paired study execution budgets."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import math


def freeze_config(config,output):
    data=(json.dumps(asdict(config),sort_keys=True,indent=2)+'\n').encode()
    path=Path(output)/'RUN_CONFIG.json'
    with path.open('xb') as stream:stream.write(data)
    return path,hashlib.sha256(data).hexdigest()


def check_config(path,digest):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Frozen study config bytes changed')


def validate_pre_tanh_result(result,config,variant):
    validation=result.get('validation')
    if not isinstance(validation,dict) or validation.get('eval_overflow')!=0:
        raise RuntimeError('Invalid validation: MAC overflow or missing validation')
    expected=dict(study_config=asdict(config),outer_steps=config.outer_steps,
        env_steps=config.outer_steps*config.num_envs,
        updates=max(0,config.outer_steps-max(5,math.ceil(config.batch_size/config.num_envs))+1)*config.utd,
        pre_tanh_reduction=variant,replay_boundary_capacity=config.actual_replay_capacity)
    for name,value in expected.items():
        if result.get(name)!=value:
            raise RuntimeError('Unpaired study execution: '+name)


def validate_network_result(result,config):
    if result.get('config')!=asdict(config):
        raise RuntimeError('Unpaired network study configuration')
    if result.get('oracle',{}).get('eval_overflow')!=0:
        raise RuntimeError('Invalid validation: MAC overflow')
