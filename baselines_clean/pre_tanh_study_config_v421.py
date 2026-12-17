"""Explicit protocol for the owner-selected two-formula pre-Tanh study."""
from dataclasses import dataclass,fields
from pathlib import Path
import math


@dataclass(frozen=True)
class PreTanhStudyConfigV421:
    schema: str = 'V421_PRE_TANH_STUDY_1'
    train_seed: int = 44
    eval_seed_base: int = 1000000044
    hidden_norm: str = 'none'
    contact_rule: str = 'v421_closed'
    pre_tanh_reg: float = .001
    utd: int = 4
    tau: float = .01
    num_envs: int = 32
    batch_size: int = 256
    replay_capacity: int = 65536
    outer_steps: int = 1000
    horizon: int = 1000
    eval_episodes: int = 100
    log_interval: int = 50

    def __post_init__(self):
        fixed=dict(schema='V421_PRE_TANH_STUDY_1',train_seed=44,eval_seed_base=1000000044,
            hidden_norm='none',contact_rule='v421_closed',pre_tanh_reg=.001,utd=4,tau=.01)
        for name,value in fixed.items():
            if type(getattr(self,name)) is not type(value) or getattr(self,name)!=value:
                raise ValueError('Study contract changed: '+name)
        for name in ('num_envs','batch_size','replay_capacity','outer_steps','horizon','eval_episodes','log_interval'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(name+' must be a positive integer')
        if self.eval_episodes>1000:raise ValueError('eval_episodes must be <=1000')
        if self.batch_size>self.actual_replay_capacity:raise ValueError('Batch exceeds replay capacity')

    @property
    def actual_replay_capacity(self):
        return max(2,math.ceil(self.replay_capacity/self.num_envs))*self.num_envs

    @classmethod
    def from_yaml(cls,path):
        import yaml
        raw=yaml.safe_load(Path(path).read_text())
        if not isinstance(raw,dict) or set(raw)-{f.name for f in fields(cls)}:
            raise ValueError('Unknown or invalid pre-Tanh study YAML fields')
        return cls(**raw)
