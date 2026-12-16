"""Opt-in Zhang Eq.(29-32) violation penalty with force execution and no Safety Shield."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67

if HAS_WARP:
    from zhang_xue.gpu.kernels.battery_debit_v388 import debit_battery_v388
    from zhang_xue.gpu.kernels.propulsion_energy_v393 import _zeng_accel_power_w_v393
    @wp.kernel
    def _move_nominal_force_v284(
        pos:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
        cand:wp.array3d(dtype=wp.float32),v_actual:wp.array3d(dtype=wp.float32),
        pos_xy:wp.array3d(dtype=wp.float32),pos_prev_xy:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        battery_comp:wp.array2d(dtype=wp.float32),net:NetworkBuffersV67,
        failed:wp.array(dtype=wp.uint8),unsafe_mask:wp.array2d(dtype=wp.uint8),
        intervention:wp.array(dtype=wp.float32),blocked:wp.array(dtype=wp.uint8),
        dt_s:float,padding_margin_m:float,pa_dc_w:float,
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
            v_actual[e,u,0]=vx
            v_actual[e,u,1]=vy
            vel[e,u,0]=vx
            vel[e,u,1]=vy
            lo=-padding_margin_m
            hi=1000.0+padding_margin_m
            x_raw=pos[e,u,0]+vx*dt_s
            y_raw=pos[e,u,1]+vy*dt_s
            nx=wp.clamp(x_raw,lo,hi)
            ny=wp.clamp(y_raw,lo,hi)
            pos[e,u,0]=nx
            pos[e,u,1]=ny
            if nx!=x_raw:
                vx=(nx-pos_prev_xy[e,u,0])/dt_s
                vel[e,u,0]=0.0
                v_actual[e,u,0]=0.0
            if ny!=y_raw:
                vy=(ny-pos_prev_xy[e,u,1])/dt_s
                vel[e,u,1]=0.0
                v_actual[e,u,1]=0.0
            pos_xy[e,u,0]=nx
            pos_xy[e,u,1]=ny
            v=wp.sqrt(vx*vx+vy*vy)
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
    def _move_nominal_force_accel_v393(
        pos:wp.array3d(dtype=wp.float32),vel:wp.array3d(dtype=wp.float32),
        cand:wp.array3d(dtype=wp.float32),v_actual:wp.array3d(dtype=wp.float32),
        pos_xy:wp.array3d(dtype=wp.float32),pos_prev_xy:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        battery_comp:wp.array2d(dtype=wp.float32),net:NetworkBuffersV67,
        failed:wp.array(dtype=wp.uint8),unsafe_mask:wp.array2d(dtype=wp.uint8),
        intervention:wp.array(dtype=wp.float32),blocked:wp.array(dtype=wp.uint8),
        dt_s:float,padding_margin_m:float,pa_dc_w:float,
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
            v_actual[e,u,0]=vx
            v_actual[e,u,1]=vy
            vel[e,u,0]=vx
            vel[e,u,1]=vy
            lo=-padding_margin_m
            hi=1000.0+padding_margin_m
            x_raw=pos[e,u,0]+vx*dt_s
            y_raw=pos[e,u,1]+vy*dt_s
            nx=wp.clamp(x_raw,lo,hi)
            ny=wp.clamp(y_raw,lo,hi)
            pos[e,u,0]=nx
            pos[e,u,1]=ny
            if nx!=x_raw:
                vx=(nx-pos_prev_xy[e,u,0])/dt_s
                vel[e,u,0]=0.0
                v_actual[e,u,0]=0.0
            if ny!=y_raw:
                vy=(ny-pos_prev_xy[e,u,1])/dt_s
                vel[e,u,1]=0.0
                v_actual[e,u,1]=0.0
            pos_xy[e,u,0]=nx
            pos_xy[e,u,1]=ny
            air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
            p_prop=_zeng_accel_power_w_v393(old_vx,old_vy,vx,vy,dt_s)
            step_j=(p_prop+15.0)*dt_s+pa_dc_w*air_s
            debit_battery_v388(battery,battery_comp,e,u,step_j)
            if battery[e,u]<=0.0:
                vel[e,u,0]=0.0
                vel[e,u,1]=0.0
                v_actual[e,u,0]=0.0
                v_actual[e,u,1]=0.0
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
        for k in range(3):violation_counts[e,k]=0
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
                    if wp.abs(x-bx)<=halfx and wp.abs(y-by)<=-fourth:
                        in_building=1
                else:
                    dx=x-bx
                    dy=y-by
                    if dx*dx+dy*dy<=halfx*halfx:
                        in_building=1
            if in_building!=0:
                entry+=1
                flags=flags|2
            for j in range(6):
                # A retired aircraft is no longer an airborne participant.
                # Use the pre-motion energy snapshot so aircraft retiring
                # DURING this tick still participate in swept safety checks.
                if j==i or battery[e,j]<=0.0:
                    continue
                dx=x-pos[e,j,0]
                dy=y-pos[e,j,1]
                if dx*dx+dy*dy<safe_distance*safe_distance:
                    collision+=1
                    flags=flags|4
                    break  # Eq.(31) is one binary indicator per UAV
        violation_counts[e,0]=entry
        violation_counts[e,1]=collision
        violation_counts[e,2]=outside
        safety_reason[e]=safety_reason[e] | wp.uint8(flags)
        zhang_r=-omega3*float(entry+collision)-omega4*float(outside)
        components[e,4]=components[e,4]+zhang_r
        reward[e]=reward[e]+zhang_r


from zhang_xue.gpu.kernels.rect_geometry_v234 import _segment_hits_rect_xy_v234
from zhang_xue.gpu.kernels.open_rect_v418 import segment_hits_open_rect_v418

if HAS_WARP:
    @wp.kernel
    def _extra_swept_penalty_v306(
        pos: wp.array3d(dtype=wp.float32),
        pos_prev_xy: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        buildings: wp.array2d(dtype=wp.float32),
        n_buildings: int, b_stride: int, safe_distance: float,
        reward: wp.array(dtype=wp.float32),
        components: wp.array2d(dtype=wp.float32),
        safety_reason: wp.array(dtype=wp.uint8),
        violation_counts: wp.array2d(dtype=wp.int32),
        blocked: wp.array(dtype=wp.uint8),
        omega3: float,
    ):
        """Optional continuous straight-segment violations not caught by Zhang's endpoint penalty.

        Uses exact saved positions before motion; works after boundary clamps or
        when battery depletion resets velocity at the end of this tick. An added violation is never double-counted
        when the original endpoint is already violating the same constraint.
        No collision avoidance or trajectory adjustment is performed.
        """
        e = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        extra_building = int(0)
        extra_pair = int(0)
        endpoint_mask = int(0)
        swept_mask = int(0)
        for i in range(6):
            if battery[e, i] <= 0.0:
                continue
            x1 = pos[e, i, 0]
            y1 = pos[e, i, 1]
            x0 = pos_prev_xy[e, i, 0]
            y0 = pos_prev_xy[e, i, 1]
            end_inside_any = int(0)
            crossed_any = int(0)
            for k in range(n_buildings):
                idx = e * b_stride + k if b_stride > 0 else k
                cx = buildings[idx, 0]
                cy = buildings[idx, 1]
                hx = buildings[idx, 2]
                fourth = buildings[idx, 3]
                if fourth < 0.0:
                    hy = -fourth
                    if wp.abs(x1-cx) <= hx and wp.abs(y1-cy) <= hy:
                        end_inside_any = 1
                    # An already-occupied convex building was charged in
                    # the previous step; exiting it is not a new crossing.
                    if wp.abs(x0-cx) > hx or wp.abs(y0-cy) > hy:
                        if _segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hx,hy) != 0:
                            crossed_any = 1
                    elif wp.abs(x0-cx) >= hx or wp.abs(y0-cy) >= hy:
                        # Boundary contact is not an occupied interior: charge
                        # a cut through the building, exempt outward/tangent exits.
                        if segment_hits_open_rect_v418(x0,y0,x1,y1,cx,cy,hx,hy) != 0:
                            crossed_any = 1
                else:
                    dx1 = x1-cx
                    dy1 = y1-cy
                    if dx1*dx1+dy1*dy1 <= hx*hx:
                        end_inside_any = 1
                    dx0 = x0-cx
                    dy0 = y0-cy
                    if dx0*dx0+dy0*dy0 > hx*hx:
                        dx = x1-x0
                        dy = y1-y0
                        denom = dx*dx+dy*dy
                        t = float(0.0)
                        if denom > 1.0e-12:
                            t = wp.clamp(-(dx0*dx+dy0*dy)/denom,0.0,1.0)
                        px = dx0+t*dx
                        py = dy0+t*dy
                        if px*px+py*py <= hx*hx:
                            crossed_any = 1
                    elif dx0*dx0+dy0*dy0 == hx*hx:
                        # An exact boundary start enters the open disk only
                        # with an inward normal velocity; tangent/outward is free.
                        if dx0*(x1-x0)+dy0*(y1-y0)<0.0:
                            crossed_any = 1
            if end_inside_any == 0 and crossed_any != 0:
                extra_building += 1
        # Pair sweep checks must require TWO active airborne participants.
        # Dead drones retain their last-known XY for telemetry, not collision.
        safe2 = safe_distance * safe_distance
        for i in range(6):
            alive_i = battery[e,i] > 0.0
            for j in range(i+1,6):
                alive_j = battery[e,j] > 0.0
                if not (alive_i and alive_j):
                    continue
                end_dx = pos[e,i,0]-pos[e,j,0]
                end_dy = pos[e,i,1]-pos[e,j,1]
                if end_dx*end_dx+end_dy*end_dy < safe2:
                    if alive_i:
                        endpoint_mask=endpoint_mask | (1 << i)
                    if alive_j:
                        endpoint_mask=endpoint_mask | (1 << j)
                    continue
                start_dx=pos_prev_xy[e,i,0]-pos_prev_xy[e,j,0]
                start_dy=pos_prev_xy[e,i,1]-pos_prev_xy[e,j,1]
                mov_dx=end_dx-start_dx
                mov_dy=end_dy-start_dy
                start_d2=start_dx*start_dx+start_dy*start_dy
                # Only forgive a resolving, monotonically separating pair.
                # Starting too close and crossing even closer is still unsafe.
                if start_d2 < safe2 and start_dx*mov_dx+start_dy*mov_dy >= 0.0:
                    continue
                denom=mov_dx*mov_dx+mov_dy*mov_dy
                t=float(0.0)
                if denom>1.0e-12:
                    t=wp.clamp(-(start_dx*mov_dx+start_dy*mov_dy)/denom,0.0,1.0)
                mdx=start_dx+t*mov_dx
                mdy=start_dy+t*mov_dy
                if mdx*mdx+mdy*mdy < safe2:
                    if alive_i:
                        swept_mask=swept_mask | (1 << i)
                    if alive_j:
                        swept_mask=swept_mask | (1 << j)
        # Eq.(31) is one collision indicator per participating UAV, including
        # every pair. A UAV already charged by the endpoint kernel is exempt.
        for i in range(6):
            bit = 1 << i
            if (swept_mask & bit) != 0 and (endpoint_mask & bit) == 0:
                extra_pair += 1
        if extra_building != 0:
            violation_counts[e,0] = violation_counts[e,0]+extra_building
        if extra_pair != 0:
            violation_counts[e,1] = violation_counts[e,1]+extra_pair
        if extra_building != 0 or extra_pair != 0:
            safety_reason[e] = safety_reason[e] | wp.uint8((2 if extra_building != 0 else 0) | (4 if extra_pair != 0 else 0))
            dr = -omega3*float(extra_building+extra_pair)
            components[e,4] = components[e,4]+dr
            reward[e] = reward[e]+dr
