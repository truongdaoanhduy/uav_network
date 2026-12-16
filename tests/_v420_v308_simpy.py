from tests._v420_v308_support import *
from tests._v420_v308_trace import *

class _CustomAirspace:
    def __init__(self, los_overrides: dict[tuple[int, int], bool] | None = None):
        self._los = los_overrides or {}
        self._coords_to_id: dict[tuple[float, float, float], int] = {}

    def register(self, node_id: int, coord: tuple[float, float, float]) -> None:
        self._coords_to_id[tuple(float(v) for v in coord)] = node_id

    def has_line_of_sight(self, p1, p2) -> bool:
        k1 = tuple(float(v) for v in p1)
        k2 = tuple(float(v) for v in p2)
        i = self._coords_to_id.get(k1)
        j = self._coords_to_id.get(k2)
        if i is None or j is None:
            return True
        return self._los.get((i, j), self._los.get((j, i), True))


class _SimPyEventBus:
    def __init__(self):
        self.events: list[dict[str, Any]] = []

    def publish(self, event_type: str, time_us: float, **kwargs):
        if event_type in (
            "packet_tx_started",
            "packet_rx_succeeded",
            "packet_rx_failed",
            "packet_dropped",
        ):
            rec = {"time_us": float(time_us), "type": event_type}
            for k in (
                "packet_id",
                "packet_type",
                "source",
                "destination",
                "destinations",
                "duration_us",
                "sinr_db",
                "reason",
                "interferers",
            ):
                if k in kwargs:
                    rec[k] = kwargs[k]
            self.events.append(rec)


class _SimPyMetrics:
    def __init__(self):
        self.mac_delay: list[float] = []
        self.e2e_delay_us: list[float] = []
        self.datapacket_arrived: set[int] = set()
        self.phy_ok = 0
        self.phy_failed = 0
        self.phy_failed_collisions = 0

    def record_phy_result(self, success: bool, has_interferers: bool):
        if success:
            self.phy_ok += 1
        else:
            self.phy_failed += 1
            if has_interferers:
                self.phy_failed_collisions += 1

    def calculate_metrics(self, packet):
        self.datapacket_arrived.add(int(packet.packet_id))
        now = float(packet.simulator.env.now)
        self.e2e_delay_us.append(now - float(packet.creation_time))


class _StaticTableRouting:
    """Thin wrapper delegating RX/ACK/queue-full admission to unmodified Greedy.packet_reception."""

    def __init__(self, simulator, my_drone, next_hop_map: dict[int, int]):
        from routing.greedy.greedy import Greedy

        self._greedy = object.__new__(Greedy)
        self._greedy.my_drone = my_drone
        self._greedy.simulator = simulator
        self.my_drone = my_drone
        self.simulator = simulator
        self.next_hop_map = next_hop_map

    def next_hop_selection(self, packet):
        dst_id = packet.dst_drone.identifier
        if dst_id in self.next_hop_map:
            packet.next_hop_id = self.next_hop_map[dst_id]
            return True, packet, False
        return False, packet, False

    def packet_reception(self, packet, src_drone_id):
        return self._greedy.packet_reception(packet, src_drone_id)

    def penalize(self, packet):
        return None


def run_simpy_timeline(
    *,
    coords: list[tuple[float, float, float]],
    schedule: list[dict[str, Any]],
    seed: int,
    duration_us: int,
    max_queue_size: int = 64,
    los_overrides: dict[tuple[int, int], bool] | None = None,
    zero_links: set[tuple[int, int]] | None = None,
    next_hop_tables: dict[int, dict[int, int]] | None = None,
    drop_ack: bool = False,
    use_feed_packet: bool = False,
    prefill_queue: dict[int, int] | None = None,
    full_source_logs: bool = False,
    trace_feed_coroutine: bool = False,
) -> dict[str, Any]:
    """Run unmodified third_party/UavNetSim MAC/PHY/Channel/Greedy.packet_reception."""
    from entities.drone import Drone
    from entities.packet import AckPacket, DataPacket
    from mac.csma_ca import CsmaCa
    from phy.channel import Channel
    from utils import config

    saved_mode = config.CHANNEL_MODE
    saved_ack_id = config.GL_ID_ACK_PACKET
    config.CHANNEL_MODE = "a2a"
    config.GL_ID_ACK_PACKET = 20000

    env = simpy.Environment()
    feed_poll_events = []
    if trace_feed_coroutine:
        # Observe original coroutine's own timeout scheduling WITHOUT
        # modifying any UavNetSim source; SimPy keeps the actual event order.
        real_timeout = env.timeout
        def observed_timeout(delay, *args, **kwargs):
            process = env.active_process
            generator = getattr(process, "_generator", None)
            frame = getattr(generator, "gi_frame", None)
            if frame is not None and frame.f_code.co_name == "feed_packet":
                node = frame.f_locals.get("self")
                feed_poll_events.append({
                    "node_id":getattr(node,"identifier",-1),
                    "time_us":float(env.now),
                    "next_timeout_us":float(delay),
                })
            return real_timeout(delay,*args,**kwargs)
        env.timeout = observed_timeout
    metrics = _SimPyMetrics()
    events = _SimPyEventBus()
    airspace = _CustomAirspace(los_overrides=los_overrides)
    for idx, c in enumerate(coords):
        airspace.register(idx, c)

    n_radios = len(coords)
    simulator = SimpleNamespace(
        env=env,
        seed=seed,
        metrics=metrics,
        event_bus=events,
        airspace=airspace,
        n_drones=n_radios,
        channel_states={i: simpy.Resource(env, capacity=1) for i in range(n_radios)},
        drones=[],
    )
    simulator.channel = Channel(env, simulator)

    if drop_ack or zero_links:
        actual_eval = simulator.channel._evaluate
        actual_busy = simulator.channel.is_busy_for
        zero_set = zero_links or set()

        def patched_eval(target, rx):
            if drop_ack and isinstance(target.packet, AckPacket):
                return -200.0, -200.0, []
            if (target.transmitter_id, rx) in zero_set:
                return -200.0, -200.0, []
            return actual_eval(target, rx)

        def patched_busy(drone, channel_id):
            if not zero_set:
                return actual_busy(drone, channel_id)
            txs = [
                t
                for t in simulator.channel.current_transmitters(channel_id)
                if t.transmitter_id != drone.identifier
                and (t.transmitter_id, drone.identifier) not in zero_set
            ]
            if not txs:
                return False
            return actual_busy(drone, channel_id)

        simulator.channel._evaluate = patched_eval
        simulator.channel.is_busy_for = patched_busy

    next_hop_tables = next_hop_tables or {}
    for i in range(n_radios):
        node = SimpleNamespace(
            identifier=i,
            env=env,
            simulator=simulator,
            coords=coords[i],
            residual_energy=20_000.0,
            sleep=False,
            enable_blocking=True,
            mac_process_finish={},
            mac_process_dict={},
            mac_process_count=0,
            transmitting_queue=queue.Queue(),
            max_queue_size=max_queue_size,
            buffer=simpy.Resource(env, capacity=1),
            inbox=simulator.channel.create_inbox_for_receiver(i),
            waiting_list=[],
        )
        simulator.drones.append(node)
        node.mac_protocol = CsmaCa(node)
        node.routing_protocol = _StaticTableRouting(
            simulator, node, next_hop_tables.get(i, {})
        )
        node.blocking = lambda n=node: Drone.blocking(n)
        node.feed_packet = lambda n=node: Drone.feed_packet(n)
        node.packet_coming = lambda p, n=node: Drone.packet_coming(n, p)
        node.receive = lambda n=node: Drone.receive(n)
        node.remove_from_queue = lambda p, n=node: Drone.remove_from_queue(n, p)
        env.process(node.receive())
        if use_feed_packet:
            env.process(node.feed_packet())

    # Optional queue prefill (for S3 queue-full relay test).
    if prefill_queue:
        for node_id, count in prefill_queue.items():
            node = simulator.drones[node_id]
            for k in range(count):
                dummy = DataPacket(
                    node,
                    dst_drone=node,
                    creation_time=0.0,
                    data_packet_id=90_000 + node_id * 100 + k,
                    data_packet_length=624,
                    simulator=simulator,
                    channel_id=0,
                )
                node.transmitting_queue.put(dummy)

    hdr_bits = config.IP_HEADER_LENGTH + config.MAC_HEADER_LENGTH + config.PHY_HEADER_LENGTH

    def _inject_at(item: dict[str, Any]):
        t0 = float(item.get("start_us", 0.0))
        if t0 > 0:
            yield env.timeout(t0)
        src = simulator.drones[int(item["src"])]
        dst = simulator.drones[int(item["dst"])]
        if "frame_bits" in item:
            frame_bits = int(item["frame_bits"])
        else:
            frame_bits = hdr_bits + 8 * int(item["payload_bytes"])
        p = DataPacket(
            src,
            dst_drone=dst,
            creation_time=float(env.now),
            data_packet_id=int(item["pid"]),
            data_packet_length=frame_bits,
            simulator=simulator,
            channel_id=0,
        )
        p.transmission_mode = int(item.get("transmission_mode", 0))
        p.next_hop_id = int(item.get("next_hop", item["dst"]))
        if item.get("direct_phy", False):
            # Controlled hidden-terminal interferer injected directly at exact t0.
            if p.transmission_mode == 1:
                src.mac_protocol.phy.broadcast(p)
            else:
                src.mac_protocol.phy.unicast(p, p.next_hop_id)
            return
        src.transmitting_queue.put(p)
        if not use_feed_packet:
            env.process(src.packet_coming(p))

    for item in schedule:
        env.process(_inject_at(item))

    # Capture CsmaCa backoff logs for S4 CW verification.
    mac_logs: list[tuple[float, str]] = []

    class _LogCapture(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if full_source_logs or "sets its back-off counter" in msg or "ACK timeout" in msg:
                mac_logs.append((float(env.now), msg))

    root_logger = logging.getLogger()
    prev_lvl = root_logger.level
    cap = _LogCapture()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(cap)
    try:
        env.run(until=duration_us)
    finally:
        root_logger.removeHandler(cap)
        root_logger.setLevel(prev_lvl)
        simulator.channel.close()
        config.CHANNEL_MODE = saved_mode
        config.GL_ID_ACK_PACKET = saved_ack_id

    ev = events.events
    data_tx = [e for e in ev if e["type"] == "packet_tx_started" and e.get("packet_type") == "DataPacket"]
    ack_tx = [e for e in ev if e["type"] == "packet_tx_started" and e.get("packet_type") == "AckPacket"]
    data_rx = [e for e in ev if e["type"] == "packet_rx_succeeded" and e.get("packet_type") == "DataPacket"]
    ack_rx = [e for e in ev if e["type"] == "packet_rx_succeeded" and e.get("packet_type") == "AckPacket"]
    ttl_drops = [e for e in ev if e["type"] == "packet_dropped" and e.get("reason") == "ttl_exceeded"]
    return {
        "events": ev,
        "mac_logs": mac_logs,
        "feed_poll_events": feed_poll_events,
        "data_tx": data_tx,
        "ack_tx": ack_tx,
        "data_rx": data_rx,
        "ack_rx": ack_rx,
        "ttl_drops": ttl_drops,
        "delivered_unique": len(metrics.datapacket_arrived),
        "e2e_delay_us": metrics.e2e_delay_us,
        "phy_ok": metrics.phy_ok,
        "phy_failed": metrics.phy_failed,
    }

__all__ = ['_CustomAirspace', '_SimPyEventBus', '_SimPyMetrics', '_StaticTableRouting', 'run_simpy_timeline']
