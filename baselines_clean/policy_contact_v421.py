"""Carry the selected contact rule through actor banks and every cached evaluation."""
from baselines_clean.contact_config_v421 import ContactRuleConfigV421

def bank_contact_rule(data):
    return ContactRuleConfigV421(contact_rule=data.get('contact_rule','v420')).contact_rule

def verify_policy_contact(payload,bank):
    if bank_contact_rule(payload)!=bank_contact_rule(bank):
        raise ValueError('Policy/evaluation contact rule mismatch')
