"""Experimental sampled moving PHY for Zhang no-shield trajectories, V330.

Does not change actual position/battery or RL transition before network.step.
At each 10ms boundary, calculate *predicted radio position* from the same
post-action velocity that _move_nominal_force_v284 applies after networking.
This eliminates the frozen-1s PHY but remains an approximation of UavNetSim's
per-request 100ms/1m stale link snapshots and continuous SimPy motion.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67

if HAS_WARP:
    @wp.kernel
    def predict_rf_pose_v330(
        pos: wp.array3d(dtype=wp.float32),
        cand: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
        rf: wp.array3d(dtype=wp.float32),
        state: NetworkBuffersV67,
        fraction: float, dt_s: float, gcs_height: float,
    ):
        e, u = wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        for k in range(3):
            rf[e,u,k] = pos[e,u,k]
        if u < 6 and battery[e,u] > 0.0 and state.radio_alive[e,u] != wp.uint8(0):
            rf[e,u,0] = pos[e,u,0] + cand[e,u,0] * dt_s * fraction
            rf[e,u,1] = pos[e,u,1] + cand[e,u,1] * dt_s * fraction
        if u == 6:
            rf[e,u,2] = pos[e,u,2] + gcs_height

    @wp.kernel
    def capture_predicted_hello_v330(
        state: NetworkBuffersV67,
        rf: wp.array3d(dtype=wp.float32),
        cand: wp.array3d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
    ):
        e, tx=wp.tid()
        if blocked[e] != wp.uint8(0):
            return
        for k in range(3):
            state.route_xyz[e,tx,k] = rf[e,tx,k]
        state.hello_offer_pose[e,tx,0] = rf[e,tx,0]
        state.hello_offer_pose[e,tx,1] = rf[e,tx,1]
        if tx < 6:
            state.hello_offer_pose[e,tx,2] = cand[e,tx,0]
            state.hello_offer_pose[e,tx,3] = cand[e,tx,1]
        else:
            state.hello_offer_pose[e,tx,2] = 0.0
            state.hello_offer_pose[e,tx,3] = 0.0

if HAS_WARP:
    @wp.kernel
    def apply_source_snapshot_policy_v330(
        state: NetworkBuffersV67,
        rf: wp.array3d(dtype=wp.float32),
        computed: wp.array3d(dtype=wp.float32),
        last_time: wp.array3d(dtype=wp.int32),
        last_episode: wp.array3d(dtype=wp.int32),
        last_tx: wp.array4d(dtype=wp.float32),
        last_rx: wp.array4d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
    ):
        e,tx,rx=wp.tid()
        if tx==rx or blocked[e]!=wp.uint8(0):
            return
        t=state.now[e]
        last=last_time[e,tx,rx]
        stale=last<0 or last_episode[e,tx,rx]!=state.episode[e] or t<last or t-last>=100_000
        if not stale:
            dtx=wp.float32(0)
            drx=wp.float32(0)
            for k in range(3):
                dx=rf[e,tx,k]-last_tx[e,tx,rx,k]
                dy=rf[e,rx,k]-last_rx[e,tx,rx,k]
                dtx+=dx*dx
                drx+=dy*dy
            # Source Sionna A2A _is_stale uses >=1m at each endpoint.
            stale=dtx>=1.0 or drx>=1.0
        if stale:
            state.gain[e,tx,rx]=computed[e,tx,rx]
            last_time[e,tx,rx]=t
            last_episode[e,tx,rx]=state.episode[e]
            for k in range(3):
                last_tx[e,tx,rx,k]=rf[e,tx,k]
                last_rx[e,tx,rx,k]=rf[e,rx,k]
