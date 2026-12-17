"""Explicit per-network V422 opt-in; no process-global mutation."""
from types import MethodType
import weakref
from baselines_clean.network_step_v422 import network_step_v422


class NetworkNoRouteV422:
    def __init__(self,network):
        if getattr(network,'_no_route_rule_v422',None) is not None:
            raise ValueError('V422 no-route rule already attached')
        if network.dims.route_mode!=2 or network.dims.neighbor82_v377!=1:
            raise ValueError('V422 no-route rule requires Neighbor82')
        self.network=weakref.proxy(network)
        self.original=weakref.WeakMethod(network.step)
        self.bound=MethodType(network_step_v422,network)
        self.closed=False
        self.contract=dict(version='V422_NO_ROUTE_BACKOFF_1',no_route_is_busy=False)
        network.step=self.bound
        network._no_route_rule_v422=self

    def close(self):
        if self.closed:return
        if self.network.step is not self.bound:
            raise RuntimeError('Restore outer network hooks before V422 close')
        self.network.step=self.original()
        del self.network._no_route_rule_v422
        self.closed=True


def attach_network_v422(network):
    return NetworkNoRouteV422(network)
