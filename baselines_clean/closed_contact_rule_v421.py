"""Owner-selected V421 closed boundary contact, separate from immutable V420."""
import hashlib
from pathlib import Path
import weakref

import warp as wp

from baselines_clean.closed_contact_kernel_v421 import extra_swept_closed_contact_v421


def _callable_ref(value):
    return weakref.WeakMethod(value) if getattr(value,'__self__',None) is not None else lambda:value


class ClosedContactRuleV421:
    def __init__(self,world):
        if not world.params.zhang_reward_no_shield or not world.params.swept_penalty_optin:
            raise ValueError('V421 closed contact requires the active no-shield swept-penalty world')
        if getattr(world,'_closed_contact_rule_v421',None) is not None:
            raise ValueError('V421 contact rule already attached')
        if world.buffers['episode_step'].numpy().any():
            raise ValueError('Attach V421 contact rule before the first rollout')
        if 'v421_contact_mode' in world.buffers:raise ValueError('Unexpected V421 contact state')
        # Extra native state makes an unmodified V420 world reject this checkpoint.
        marker=wp.full(world.envs,1,dtype=wp.uint8,device=world.device)
        self.world=weakref.proxy(world);self.closed=False;self.replaced_launches=0
        self.original={key:_callable_ref(getattr(world,key)) for key in (
            '_launch','export_state_dict','validate_state_dict','load_state_dict')}
        kernel=Path(__file__).with_name('closed_contact_kernel_v421.py')
        self.contract=dict(version='V421_CLOSED_CONTACT_1',rule='v421_closed',
            tangent_contact=True,boundary_start_contact=True,strict_interior_exit='legacy_no_duplicate',
            kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest())
        self.wrapped={'_launch':self._launch,'export_state_dict':self._export,
                      'validate_state_dict':self._validate,'load_state_dict':self._load}
        world.buffers['v421_contact_mode']=marker
        for key,value in self.wrapped.items():setattr(world,key,value)
        world._closed_contact_rule_v421=self

    def _launch(self,kernel,dim,args):
        if kernel.key=='_extra_swept_penalty_v306':
            kernel=extra_swept_closed_contact_v421
            self.replaced_launches+=1
        return self.original['_launch']()(kernel,dim,args)

    def _check(self,state):
        if state.get('v421_contact_contract')!=self.contract:
            raise ValueError('V421 contact contract mismatch')

    def _export(self):
        state=self.original['export_state_dict']()()
        state['v421_contact_contract']=dict(self.contract)
        return state

    def _validate(self,state):
        self._check(state)
        return self.original['validate_state_dict']()(state)

    def _load(self,state):
        self._check(state)
        return self.original['load_state_dict']()(state)

    def close(self):
        if self.closed:return
        world=self.world
        if any(getattr(world,key) is not value for key,value in self.wrapped.items()):
            raise RuntimeError('Restore outer world hooks before detaching V421 contact rule')
        for key,value in self.original.items():setattr(world,key,value())
        del world.buffers['v421_contact_mode']
        del world._closed_contact_rule_v421
        self.closed=True
