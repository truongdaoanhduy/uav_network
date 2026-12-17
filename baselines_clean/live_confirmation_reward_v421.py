"""Opt-in V421 signed live-TP credit; V420 physics and cognition remain unchanged.

Original first-crossing credit is retained. A lost live confirmation debits
omega2; recovering it refunds omega2. Total undiscounted target credit is
omega2 * current_live_TP, so repeat cycles cannot mint additional credit.
"""
import hashlib
from pathlib import Path

from zhang_xue.gpu.state_v67 import wp
from zhang_xue.gpu.mission_v288 import OMEGA2_V288


@wp.kernel
def _adjust_live_credit_v421(active:wp.array2d(dtype=wp.uint8),
        first:wp.array2d(dtype=wp.uint8),previous:wp.array2d(dtype=wp.uint8),
        step:wp.array(dtype=wp.int32),applied_step:wp.array(dtype=wp.int32),
        blocked:wp.array(dtype=wp.uint8),failed:wp.array(dtype=wp.uint8),
        reward:wp.array(dtype=wp.float32),components:wp.array2d(dtype=wp.float32),
        discovery:wp.array(dtype=wp.float32),adjustment:wp.array(dtype=wp.float32),
        drops:wp.array(dtype=wp.int32),reacquired:wp.array(dtype=wp.int32),omega2:float):
    e=wp.tid()
    if applied_step[e]==step[e]:return
    applied_step[e]=step[e]
    adjustment[e]=0.0;drops[e]=0;reacquired[e]=0
    if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):return
    change=int(0)
    for cell in range(active.shape[1]):
        now=int(active[e,cell]);before=int(previous[e,cell]);novel=int(first[e,cell])
        change+=now-before-novel
        if before==1 and now==0:drops[e]+=1
        if before==0 and now==1 and novel==0:reacquired[e]+=1
        previous[e,cell]=active[e,cell]
    extra=omega2*float(change)
    reward[e]+=extra;components[e,1]+=extra;discovery[e]+=extra
    adjustment[e]=extra


@wp.kernel
def _clear_live_credit_v421(selected:wp.array(dtype=wp.uint8),
        previous:wp.array2d(dtype=wp.uint8),applied_step:wp.array(dtype=wp.int32),
        adjustment:wp.array(dtype=wp.float32),drops:wp.array(dtype=wp.int32),
        reacquired:wp.array(dtype=wp.int32)):
    e=wp.tid()
    if selected[e]==wp.uint8(0):return
    for cell in range(previous.shape[1]):previous[e,cell]=wp.uint8(0)
    applied_step[e]=-1;adjustment[e]=0.0;drops[e]=0;reacquired[e]=0


class LiveConfirmationRewardV421:
    """Attach explicitly before rollout/restoration; reset/checkpoint state is in buffers."""
    NAMES=('live_confirm_prev_v421','live_confirm_applied_step_v421',
           'live_confirm_adjust_v421','live_confirm_drops_v421','live_confirm_reacq_v421')

    def __init__(self,world):
        p=world.params
        if not all(getattr(p,name,False) for name in (
                'neighbor82_v377','zhang_once_per_cell_v387','zhang_require_truth_v395',
                'enable_tp_unlatch','enforce_xue_blackout_c3_v395','c3_gates_cognition_v401')):
            raise ValueError('V421 live reward requires strict C3, truth eligibility and once-per-cell V420')
        if world.buffers['episode_step'].numpy().any():
            raise ValueError('Attach V421 reward before the first rollout, then restore full state if needed')
        if getattr(world,'_live_confirmation_hook_v421',None) is not None:
            raise ValueError('V421 live reward is already attached')
        self.world=world;self.closed=False
        b=world.buffers;dev=world.device
        if any(name in b for name in self.NAMES):raise ValueError('Unexpected existing V421 reward buffers')
        # Allocate privately first: an OOM must not leave half an attachment.
        fresh={self.NAMES[0]:wp.zeros(b['gcs_tp_active'].shape,dtype=wp.uint8,device=dev),
               self.NAMES[1]:wp.full(world.envs,-1,dtype=wp.int32,device=dev),
               self.NAMES[2]:wp.zeros(world.envs,dtype=wp.float32,device=dev)}
        for name in self.NAMES[3:]:fresh[name]=wp.zeros(world.envs,dtype=wp.int32,device=dev)
        self.original_step=world.step_radio_power
        self.original_reset=world._reset_with_device_mask
        self.original_export=world.export_state_dict
        self.original_validate=world.validate_state_dict
        self.original_load=world.load_state_dict
        self.contract=dict(version='V421_LIVE_CONFIRMATION_DELTA_1',omega2=float(OMEGA2_V288),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        self.wrapped_step=self._step;self.wrapped_reset=self._reset
        self.wrapped_export=self._export;self.wrapped_validate=self._validate;self.wrapped_load=self._load
        b.update(fresh)
        world.step_radio_power=self.wrapped_step
        world._reset_with_device_mask=self.wrapped_reset
        world.export_state_dict=self.wrapped_export
        world.validate_state_dict=self.wrapped_validate
        world.load_state_dict=self.wrapped_load
        world._live_confirmation_hook_v421=self

    def apply(self):
        if self.closed:raise RuntimeError('V421 live reward is detached')
        w=self.world;b=w.buffers
        w._launch(_adjust_live_credit_v421,w.envs,[b['gcs_tp_active'],b['v288_crossed'],
            b[self.NAMES[0]],b['episode_step'],b[self.NAMES[1]],b['step_blocked'],b['failed'],
            b['reward'],b['reward_components'],b['v288_discovery_bonus'],b[self.NAMES[2]],
            b[self.NAMES[3]],b[self.NAMES[4]],float(OMEGA2_V288)])

    def _step(self,*args,**kwargs):
        result=self.original_step(*args,**kwargs)
        self.apply()
        return result

    def _reset(self,selected):
        w=self.world;b=w.buffers
        w._launch(_clear_live_credit_v421,w.envs,[selected,*[b[name] for name in self.NAMES]])
        return self.original_reset(selected)

    def _export(self):
        state=self.original_export()
        state['v421_reward_contract']=dict(self.contract)
        return state

    def _check_contract(self,state):
        if state.get('v421_reward_contract')!=self.contract:
            raise ValueError('V421 reward contract mismatch')

    def _validate(self,state):
        self._check_contract(state)
        return self.original_validate(state)

    def _load(self,state):
        self._check_contract(state)
        return self.original_load(state)

    def close(self):
        if self.closed:return
        w=self.world
        if (w.step_radio_power is not self.wrapped_step or w._reset_with_device_mask is not self.wrapped_reset
                or w.export_state_dict is not self.wrapped_export or w.validate_state_dict is not self.wrapped_validate
                or w.load_state_dict is not self.wrapped_load):
            raise RuntimeError('Restore outer world hooks before detaching V421 reward')
        w.step_radio_power=self.original_step;w._reset_with_device_mask=self.original_reset
        w.export_state_dict=self.original_export;w.validate_state_dict=self.original_validate
        w.load_state_dict=self.original_load
        del w._live_confirmation_hook_v421
        for name in self.NAMES:del w.buffers[name]
        self.closed=True
