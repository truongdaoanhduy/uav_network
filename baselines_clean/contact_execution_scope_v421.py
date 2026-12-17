"""Prevent the V421 scientific rule from being dropped by unsupported legacy modes."""
from baselines_clean.contact_config_v421 import ContactRuleConfigV421

def require_deferred_contact_mode_v421(args,*,async_eval_device=None,mode=None):
    rule=ContactRuleConfigV421(contact_rule=getattr(args,'contact_rule','v420')).contact_rule
    if rule=='v420':return
    selected_mode=mode if mode is not None else getattr(args,'mode','single_gpu')
    online=(int(getattr(args,'eval_interval',0))>0 and int(getattr(args,'eval_envs',0))>0)
    if selected_mode!='single_gpu' or async_eval_device is not None or online:
        raise ValueError('V421 closed contact requires single_gpu train-only with deferred '
                         'Eval4000/Test1000; legacy online/async/dual modes do not carry this contract')
