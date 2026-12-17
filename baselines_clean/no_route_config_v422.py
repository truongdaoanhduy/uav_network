"""Validated configuration for a paired V421/V422 MAC evaluation."""
from dataclasses import dataclass,fields
from pathlib import Path


@dataclass(frozen=True)
class NoRouteStudyConfigV422:
    schema: str = 'V422_NO_ROUTE_STUDY_1'
    seed_base: int = 1000000044
    contact_rule: str = 'v421_closed'
    episodes: int = 100
    horizon: int = 1000

    def __post_init__(self):
        for name,value in dict(schema='V422_NO_ROUTE_STUDY_1',seed_base=1000000044,
                               contact_rule='v421_closed').items():
            if type(getattr(self,name)) is not type(value) or getattr(self,name)!=value:
                raise ValueError('V422 contract changed: '+name)
        for name in ('episodes','horizon'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(name+' must be a positive integer')
        if self.episodes>1000:raise ValueError('episodes must be <=1000')
        if self.horizon>1000:raise ValueError('horizon must be <=1000')

    @classmethod
    def from_yaml(cls,path):
        import yaml
        raw=yaml.safe_load(Path(path).read_text())
        if not isinstance(raw,dict) or set(raw)-{f.name for f in fields(cls)}:
            raise ValueError('Unknown V422 study configuration fields')
        return cls(**raw)
