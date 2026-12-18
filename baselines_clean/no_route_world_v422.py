"""Owner-authorized V422 no-route scheduling, with explicit scenario checkpoint identity."""
import hashlib
from pathlib import Path
import weakref
import warp as wp
from baselines_clean.no_route_network_v422 import attach_network_v422


class NoRouteWorldV422:
    def __init__(self,world):
        if getattr(world,'_no_route_world_v422',None) is not None:
            raise ValueError('V422 world rule already attached')
        if getattr(world,'_closed_contact_rule_v421',None) is None:
            raise ValueError('V422 study requires V421 closed contact')
        if world.buffers['episode_step'].numpy().any():
            raise ValueError('Attach V422 before the first rollout')
        if 'v422_no_route_mode' in world.buffers:
            raise ValueError('Unexpected V422 scenario state')
        root=Path(__file__).resolve().parents[1]
        kernel=root/'baselines_clean/events_v422.py'
        dispatch=Path(__file__).with_name('network_step_v422.py')
        self.contract=dict(version='V422_NO_ROUTE_BACKOFF_1',no_route_is_busy=False,
            kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
            dispatch_sha256=hashlib.sha256(dispatch.read_bytes()).hexdigest())
        self.world=weakref.proxy(world);self.closed=False
        self.original={k:getattr(world,k)
            for k in ('export_state_dict','validate_state_dict','load_state_dict')}
        mode_buf=wp.full(world.envs,1,dtype=wp.uint8,device=world.device)
        self.network_hook=attach_network_v422(world.network)
        self.wrapped=dict(export_state_dict=self.export,validate_state_dict=self.validate,
                          load_state_dict=self.load)
        world.buffers['v422_no_route_mode']=mode_buf
        for key,value in self.wrapped.items():setattr(world,key,value)
        world._no_route_world_v422=self

    def export(self):
        state=self.original['export_state_dict']()
        state['v422_no_route_contract']=dict(self.contract)
        return state

    def validate(self,state):
        if state.get('v422_no_route_contract')!=self.contract:
            raise ValueError('V422 no-route scenario contract mismatch')
        return self.original['validate_state_dict'](state)

    def load(self,state):
        self.validate(state)
        return self.original['load_state_dict'](state)

    def close(self):
        if self.closed:return
        if any(getattr(self.world,k) is not v for k,v in self.wrapped.items()):
            raise RuntimeError('Restore outer world hooks before V422 close')
        self.network_hook.close()
        for key,value in self.original.items():setattr(self.world,key,value)
        del self.world.buffers['v422_no_route_mode']
        del self.world._no_route_world_v422
        self.closed=True
