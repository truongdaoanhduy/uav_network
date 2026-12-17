"""Explicit scientific contact modes; V420 remains available for historical runs."""
from dataclasses import dataclass
from pathlib import Path

RULES=('v420','v421_closed')


@dataclass(frozen=True)
class ContactRuleConfigV421:
    contact_rule:str='v420'

    def __post_init__(self):
        if self.contact_rule not in RULES:
            raise ValueError('Unknown contact rule; choose v420 or v421_closed')

    @property
    def version(self):
        return 'V421_CLOSED_CONTACT_1' if self.contact_rule=='v421_closed' else 'V420_LOCKED'

    @classmethod
    def from_yaml(cls,path):
        import yaml
        data=yaml.safe_load(Path(path).read_text())
        if (not isinstance(data,dict) or set(data)!={'schema','contact_rule'}
                or data['schema']!='V421_CONTACT_CONFIG_1'):
            raise ValueError('Invalid V421 contact YAML schema/fields')
        return cls(contact_rule=data['contact_rule'])
