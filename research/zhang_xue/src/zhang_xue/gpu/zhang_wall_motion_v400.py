"""V400 bounded wall braking with separate commanded velocity and accepted displacement.

Legacy V284/V393 kernel ABI remains unchanged for reproducibility; production
uses these explicitly parameterized wall-aware kernels.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67
if HAS_WARP:
    from zhang_xue.gpu.kernels.battery_debit_v388 import debit_battery_v388
    from zhang_xue.gpu.kernels.propulsion_energy_v393 import _zeng_accel_power_w_v393

    @wp.func
    def _bounded_wall_brake_v400(old_vx:float,old_vy:float,vx:float,vy:float,
        stop_x:int,stop_y:int,a_max:float,dt_s:float)->wp.vec2:
        tx=0.0 if stop_x!=0 else vx
        ty=0.0 if stop_y!=0 else vy
        dx=tx-old_vx
        dy=ty-old_vy
        distance=wp.sqrt(dx*dx+dy*dy)
        allowed=wp.max(0.0,a_max*dt_s)
        if distance>allowed and distance>1.e-12:
            ratio=allowed/distance
            tx=old_vx+dx*ratio
            ty=old_vy+dy*ratio
        return wp.vec2(tx,ty)

    @wp.func
    def _wall_contact_kinematics_v406(
        x0:float,y0:float,vx_cmd:float,vy_cmd:float,
        nx:float,ny:float,stop_x:int,stop_y:int,dt_s:float,
    )->wp.vec4:
        """Return physical translation velocity and actual *post-contact* velocity.

        Wall impulse is external, not an imaginary outward UAV velocity.
        Each coordinate is independent; tangential free velocity stays exact.
        """
        vx_phys=(nx-x0)/dt_s if stop_x!=0 else vx_cmd
        vy_phys=(ny-y0)/dt_s if stop_y!=0 else vy_cmd
        vx_post=0.0 if stop_x!=0 else vx_cmd
        vy_post=0.0 if stop_y!=0 else vy_cmd
        return wp.vec4(vx_phys,vy_phys,vx_post,vy_post)

    @wp.kernel
    def _move_nominal_force_v400(
        pos:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
        cand:wp.array3d(dtype=wp.float32),v_actual:wp.array3d(dtype=wp.float32),
        pos_xy:wp.array3d(dtype=wp.float32),pos_prev_xy:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        battery_comp:wp.array2d(dtype=wp.float32),net:NetworkBuffersV67,
        failed:wp.array(dtype=wp.uint8),unsafe_mask:wp.array2d(dtype=wp.uint8),
        intervention:wp.array(dtype=wp.float32),blocked:wp.array(dtype=wp.uint8),
        dt_s:float,padding_margin_m:float,pa_dc_w:float,a_max:float,
    ):
        e=wp.tid()
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        intervention[e]=0.0
        for u in range(6):
            unsafe_mask[e,u]=wp.uint8(0)
            pos_prev_xy[e,u,0]=pos[e,u,0]
            pos_prev_xy[e,u,1]=pos[e,u,1]
            if battery[e,u]<=0.0:
                battery_comp[e,u]=0.0
                v_actual[e,u,0]=0.0
                v_actual[e,u,1]=0.0
                vel[e,u,0]=0.0
                vel[e,u,1]=0.0
                net.radio_alive[e,u]=wp.uint8(0)
                continue
            vx=cand[e,u,0]
            vy=cand[e,u,1]
            old_vx=vel[e,u,0]
            old_vy=vel[e,u,1]
            x0=pos[e,u,0]
            y0=pos[e,u,1]
            lo=-padding_margin_m
            hi=1000.0+padding_margin_m
            x_raw=x0+vx*dt_s
            y_raw=y0+vy*dt_s
            nx=wp.clamp(x_raw,lo,hi)
            ny=wp.clamp(y_raw,lo,hi)
            stop_x=int(nx!=x_raw)
            stop_y=int(ny!=y_raw)
            kin=_wall_contact_kinematics_v406(
                x0,y0,vx,vy,nx,ny,stop_x,stop_y,dt_s)
            vx_phys=kin[0]
            vy_phys=kin[1]
            pos[e,u,0]=nx
            pos[e,u,1]=ny
            pos_xy[e,u,0]=nx
            pos_xy[e,u,1]=ny
            v_actual[e,u,0]=vx_phys
            v_actual[e,u,1]=vy_phys
            vel[e,u,0]=kin[2]
            vel[e,u,1]=kin[3]
            v=wp.sqrt(vx_phys*vx_phys+vy_phys*vy_phys)
            x=v*v/(2.0*4.03*4.03)
            p_blade=79.86*(1.0+3.0*v*v/14400.0)
            p_ind=88.63*wp.sqrt(1.0/(wp.sqrt(1.0+x*x)+x))
            p_par=0.5*0.6*1.225*0.05*0.503*v*v*v
            air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
            step_j=(p_blade+p_ind+p_par+15.0)*dt_s+pa_dc_w*air_s
            debit_battery_v388(battery,battery_comp,e,u,step_j)
            if battery[e,u]<=0.0:
                vel[e,u,0]=0.0
                vel[e,u,1]=0.0
                v_actual[e,u,0]=0.0
                v_actual[e,u,1]=0.0
                net.radio_alive[e,u]=wp.uint8(0)

    @wp.kernel
    def _move_nominal_force_accel_v400(
        pos:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
        cand:wp.array3d(dtype=wp.float32),v_actual:wp.array3d(dtype=wp.float32),
        pos_xy:wp.array3d(dtype=wp.float32),pos_prev_xy:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        battery_comp:wp.array2d(dtype=wp.float32),net:NetworkBuffersV67,
        failed:wp.array(dtype=wp.uint8),unsafe_mask:wp.array2d(dtype=wp.uint8),
        intervention:wp.array(dtype=wp.float32),blocked:wp.array(dtype=wp.uint8),
        dt_s:float,padding_margin_m:float,pa_dc_w:float,a_max:float,
    ):
        e=wp.tid()
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        intervention[e]=0.0
        for u in range(6):
            unsafe_mask[e,u]=wp.uint8(0)
            pos_prev_xy[e,u,0]=pos[e,u,0]
            pos_prev_xy[e,u,1]=pos[e,u,1]
            if battery[e,u]<=0.0:
                battery_comp[e,u]=0.0
                v_actual[e,u,0]=0.0
                v_actual[e,u,1]=0.0
                vel[e,u,0]=0.0
                vel[e,u,1]=0.0
                net.radio_alive[e,u]=wp.uint8(0)
                continue
            vx=cand[e,u,0]
            vy=cand[e,u,1]
            old_vx=vel[e,u,0]
            old_vy=vel[e,u,1]
            x0=pos[e,u,0]
            y0=pos[e,u,1]
            lo=-padding_margin_m
            hi=1000.0+padding_margin_m
            x_raw=x0+vx*dt_s
            y_raw=y0+vy*dt_s
            nx=wp.clamp(x_raw,lo,hi)
            ny=wp.clamp(y_raw,lo,hi)
            stop_x=int(nx!=x_raw)
            stop_y=int(ny!=y_raw)
            kin=_wall_contact_kinematics_v406(
                x0,y0,vx,vy,nx,ny,stop_x,stop_y,dt_s)
            vx_phys=kin[0]
            vy_phys=kin[1]
            pos[e,u,0]=nx
            pos[e,u,1]=ny
            pos_xy[e,u,0]=nx
            pos_xy[e,u,1]=ny
            v_actual[e,u,0]=vx_phys
            v_actual[e,u,1]=vy_phys
            vel[e,u,0]=kin[2]
            vel[e,u,1]=kin[3]
            air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
            # Wall contact absorbs the normal stopping impulse; do not bill
            # the UAV's rotors for fictitious wall deceleration or acceleration.
            # Do not erase acceleration when velocity reverses into the wall.
            v0x_e=vx_phys if stop_x!=0 and wp.abs(vx_phys)<=wp.abs(old_vx) and old_vx*vx_phys>=0.0 else old_vx
            v0y_e=vy_phys if stop_y!=0 and wp.abs(vy_phys)<=wp.abs(old_vy) and old_vy*vy_phys>=0.0 else old_vy
            p_prop=_zeng_accel_power_w_v393(v0x_e,v0y_e,vx_phys,vy_phys,dt_s)
            step_j=(p_prop+15.0)*dt_s+pa_dc_w*air_s
            debit_battery_v388(battery,battery_comp,e,u,step_j)
            if battery[e,u]<=0.0:
                vel[e,u,0]=0.0
                vel[e,u,1]=0.0
                v_actual[e,u,0]=0.0
                v_actual[e,u,1]=0.0
                net.radio_alive[e,u]=wp.uint8(0)

