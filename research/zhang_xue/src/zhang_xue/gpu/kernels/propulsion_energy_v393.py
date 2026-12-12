"""V393 opt-in, Zeng 2019 Appendix A Eq69 + positive kinetic delta.

Float32 Warp parity counterpart to zhang_xue.mobility.rotary_energy:
`zeng_propulsion_power_with_accel_w`. It is NOT the original Zhang steady
level flight model and must never silently replace historic baselines.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.func
    def _zeng_accel_power_w_v393(v0x:float,v0y:float,
                                   v1x:float,v1y:float,dt_s:float)->float:
        v0=wp.sqrt(v0x*v0x+v0y*v0y)
        v1=wp.sqrt(v1x*v1x+v1y*v1y)
        avg=(v0+v1)*0.5
        ax=(v1x-v0x)/wp.max(1.0e-6,dt_s)
        ay=(v1y-v0y)/wp.max(1.0e-6,dt_s)
        kappa=wp.sqrt(1.0+(ax*ax+ay*ay)/(9.81*9.81))
        x=avg*avg/(2.0*4.03*4.03)
        p_blade=79.86*(1.0+3.0*avg*avg/14400.0)
        # Rationalized induced-power expression avoids catastrophic cancellation.
        ind_inner=kappa*kappa/(wp.sqrt(kappa*kappa+x*x)+x)
        p_ind=88.63*kappa*wp.sqrt(ind_inner)
        p_par=0.5*0.6*1.225*0.05*0.503*avg*avg*avg
        delta_ke=wp.max(0.0,0.5*2.0*(v1*v1-v0*v0))
        p_kin=delta_ke/(0.70*wp.max(1.0e-6,dt_s))
        return p_blade+p_ind+p_par+p_kin
