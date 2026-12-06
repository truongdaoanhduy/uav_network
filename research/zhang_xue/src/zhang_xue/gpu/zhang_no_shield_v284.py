"""Opt-in Zhang Eq.(29-32) violation penalty with force execution and no Safety Shield."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67

if HAS_WARP:
    @wp.kernel
    def _move_nominal_force_v284(
        pos:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
        cand:wp.array3d(dtype=wp.float32),v_actual:wp.array3d(dtype=wp.float32),
        pos_xy:wp.array3d(dtype=wp.float32),battery:wp.array2d(dtype=wp.float32),
        battery_comp:wp.array2d(dtype=wp.float32),net:NetworkBuffersV67,
        failed:wp.array(dtype=wp.uint8),unsafe_mask:wp.array2d(dtype=wp.uint8),
        intervention:wp.array(dtype=wp.float32),blocked:wp.array(dtype=wp.uint8),
        dt_s:float,pa_dc_w:float,
    ):
        e=wp.tid()
        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
            return
        intervention[e]=0.0
        for u in range(6):
            unsafe_mask[e,u]=wp.uint8(0)
            if battery[e,u]<=0.0:
                v_actual[e,u,0]=0.0
                v_actual[e,u,1]=0.0
                vel[e,u,0]=0.0
                vel[e,u,1]=0.0
                net.radio_alive[e,u]=wp.uint8(0)
                continue
            vx=cand[e,u,0]
            vy=cand[e,u,1]
            v_actual[e,u,0]=vx
            v_actual[e,u,1]=vy
            vel[e,u,0]=vx
            vel[e,u,1]=vy
            pos[e,u,0]=pos[e,u,0]+vx*dt_s
            pos[e,u,1]=pos[e,u,1]+vy*dt_s
            pos_xy[e,u,0]=pos[e,u,0]
            pos_xy[e,u,1]=pos[e,u,1]
            v=wp.sqrt(vx*vx+vy*vy)
            x=v*v/(2.0*4.03*4.03)
            p_blade=79.86*(1.0+3.0*v*v/14400.0)
            p_ind=88.63*wp.sqrt(1.0/(wp.sqrt(1.0+x*x)+x))
            p_par=0.5*0.6*1.225*0.05*0.503*v*v*v
            air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
            step_j=(p_blade+p_ind+p_par+15.0)*dt_s+pa_dc_w*air_s
            y_k=-step_j-battery_comp[e,u]
            t_k=battery[e,u]+y_k
            battery_comp[e,u]=(t_k-battery[e,u])-y_k
            battery[e,u]=wp.max(0.0,t_k)
            if battery[e,u]<=0.0:
                net.radio_alive[e,u]=wp.uint8(0)

    @wp.kernel
    def _zhang_penalty_v284(
        pos:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        buildings:wp.array2d(dtype=wp.float32),
        n_buildings:int,b_stride:int,safe_distance:float,
        reward:wp.array(dtype=wp.float32),
        components:wp.array2d(dtype=wp.float32),
        safety_reason:wp.array(dtype=wp.uint8),
        violation_counts:wp.array2d(dtype=wp.int32),
        blocked:wp.array(dtype=wp.uint8),omega3:float,omega4:float,
    ):
        e=wp.tid()
        if blocked[e]!=wp.uint8(0):
            return
        entry=int(0)
        collision=int(0)
        outside=int(0)
        flags=int(0)
        for i in range(6):
            if battery[e,i]<=0.0:
                continue
            x=pos[e,i,0]
            y=pos[e,i,1]
            if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
                outside+=1
                flags=flags|1
            in_building=int(0)
            for k in range(n_buildings):
                idx=e*b_stride+k if b_stride>0 else k
                bx=buildings[idx,0]
                by=buildings[idx,1]
                halfx=buildings[idx,2]
                fourth=buildings[idx,3]
                if fourth<0.0:
                    if wp.abs(x-bx)<halfx and wp.abs(y-by)<-fourth:
                        in_building=1
                else:
                    dx=x-bx
                    dy=y-by
                    if dx*dx+dy*dy<halfx*halfx:
                        in_building=1
            if in_building!=0:
                entry+=1
                flags=flags|2
            for j in range(i+1,6):
                if battery[e,j]<=0.0:
                    continue
                dx=x-pos[e,j,0]
                dy=y-pos[e,j,1]
                if dx*dx+dy*dy<safe_distance*safe_distance:
                    collision+=2
                    flags=flags|4
        violation_counts[e,0]=entry
        violation_counts[e,1]=collision
        violation_counts[e,2]=outside
        safety_reason[e]=wp.uint8(flags)
        zhang_r=-omega3*float(entry+collision)-omega4*float(outside)
        components[e,4]=components[e,4]+zhang_r
        reward[e]=reward[e]+zhang_r
