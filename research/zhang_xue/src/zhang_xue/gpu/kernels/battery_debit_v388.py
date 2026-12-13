"""Shared clamped Kahan debit; zero energy has no carried compensation."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.func
    def debit_battery_v388(battery:wp.array2d(dtype=wp.float32),
        comp:wp.array2d(dtype=wp.float32),e:int,u:int,joules:float):
        # Effective Kahan balance may be exhausted even when the raw float
        # battery is still positive. This must also hold on zero-debit ticks.
        if battery[e,u]<=0.0 or battery[e,u]-comp[e,u]<=0.0:
            battery[e,u]=0.0
            comp[e,u]=0.0
            return
        if joules <= 0.0:
            return
        y=-joules-comp[e,u]
        value=battery[e,u]+y
        comp[e,u]=(value-battery[e,u])-y
        battery[e,u]=wp.max(0.0,value)
        if battery[e,u]<=0.0:comp[e,u]=0.0
