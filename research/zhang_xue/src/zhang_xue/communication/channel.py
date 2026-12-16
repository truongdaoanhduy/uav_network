from .common import *


class _NetworkChannelMixin:

    def _channel_overlaps(self, ch_a: int, ch_b: int) -> bool:
        if not getattr(self,'source_multichannel',False):
            return True
        return abs(int(ch_a)-int(ch_b))<5

    def _aggregate_rx_power_at(self, node_id: int, channel_id: int = 1) -> float:
        total_w=0.0
        for j in range(self.radio_n):
            if j==node_id or not self.radio_alive[j]:continue
            radio=self.radios[j]
            if radio.mac_state in (ST_TX_DATA,ST_TX_MAC_ACK) and self._channel_overlaps(channel_id,radio.tx_channel_id):
                power=radio.tx_frame_power_w if radio.tx_frame_power_w>0. else self.tx_power_per_radio[j]
                total_w+=power*self.chan_gain[j,node_id]
        return total_w

    def _selected_cca_channel(self, node_id: int) -> int:
        radio=self.radios[node_id]
        return int(getattr(radio.active_pkt,'channel_id',radio.tx_channel_id))

    def _is_channel_busy_at(self, node_id: int) -> bool:
        return bool(self._aggregate_rx_power_at(node_id,self._selected_cca_channel(node_id)) >= self.cca_th_w)


    def _compute_interference_at(self,rx:int,exclude_tx:int,channel_id:int=1)->float:
        interf=0.0
        for m in range(self.radio_n):
            if m==rx or m==exclude_tx or not self.radio_alive[m]:continue
            radio=self.radios[m]
            if radio.mac_state in (ST_TX_DATA,ST_TX_MAC_ACK) and self._channel_overlaps(channel_id,radio.tx_channel_id):
                power=radio.tx_frame_power_w if radio.tx_frame_power_w>0. else self.tx_power_per_radio[m]
                interf+=power*self.chan_gain[m,rx]
        return interf


    def _start_tx(self, tx: int, is_ack: bool, ready_mask: int = 0) -> None:
        r = self.radios[tx]
        # RF is latched at the instant transmission begins, not decoded using
        # a later learned power or a different receiver channel.
        r.tx_frame_power_w=float(self.tx_power_per_radio[tx])
        r.tx_channel_id=int(getattr(r.active_pkt,'channel_id',1)) if not is_ack else int(r.ack_pend_channel)
        # DIFS/backoff can outlive the packet selected while the radio was idle.
        if not is_ack and r.active_pkt is not None and self.sim_time_us >= r.active_pkt.expire_us:
            self.stats["drop_ttl"] += 1
            r.active_pkt = None
            r.active_next_hop = -1
            r.retx_cnt = 0
            r.backoff_frozen = False
            r.backoff_rem_us = 0
            r.mac_state = ST_IDLE
            r.state_end_us = INF_TIME_US
            return
        # Half-duplex: if tx was receiving something, corrupt its RX immediately
        if r.rx_locked_tx >= 0:
            r.rx_corrupted = True
            self.stats["half_duplex_drops"] += 1

        if is_ack:
            dur = TX_MAC_ACK_US
            r.mac_state = ST_TX_MAC_ACK
            r.state_end_us = self.sim_time_us + dur
            r.tx_is_ack = True
            r.tx_pkt_id = r.ack_pend_pkt_id
            r.tx_ack_dst = r.ack_pend_dst
            pkt_ref = None
            pkt_id = r.ack_pend_pkt_id
        else:
            assert r.active_pkt is not None
            dur = r.active_pkt.tx_duration_us
            r.mac_state = ST_TX_DATA
            r.state_end_us = self.sim_time_us + dur
            r.tx_is_ack = False
            r.tx_pkt_id = r.active_pkt.pkt_id
            r.tx_ack_dst = -1
            pkt_ref = r.active_pkt
            pkt_id = r.active_pkt.pkt_id

        # Notify all other radios: freeze backoff / update RX lock / update mid-packet interference
        for rx in range(self.radio_n):
            if rx == tx:
                continue
            rr = self.radios[rx]
            p_rx = r.tx_frame_power_w * self.chan_gain[tx, rx]

            # Freeze ongoing DIFS or BACKOFF if aggregate CCA energy exceeds threshold
            # Same-slot contenders were selected before any of them started TX.
            # They cannot carrier-sense one another's simultaneous preambles.
            same_slot = bool(ready_mask & (1 << rx))
            if not same_slot and self._aggregate_rx_power_at(rx,self._selected_cca_channel(rx)) >= self.cca_th_w:
                if rr.mac_state == ST_DIFS:
                    rr.mac_state = ST_IDLE
                    rr.state_end_us = INF_TIME_US
                elif rr.mac_state == ST_BACKOFF:
                    rr.backoff_rem_us = max(0, rr.state_end_us - self.sim_time_us)
                    rr.backoff_frozen = True
                    rr.mac_state = ST_IDLE
                    rr.state_end_us = INF_TIME_US

            # Half-duplex check: transmitting radio cannot lock onto incoming signal
            if rr.mac_state in (ST_TX_DATA, ST_TX_MAC_ACK):
                continue

            if not self.radio_alive[rx]:
                continue
            if rr.rx_locked_tx < 0:
                # PHY acquisition must not use the carrier-sense (CCA) threshold.
                # Upstream UavNetSim/channel.py decodes by SINR; CCA only freezes MAC.
                # This prefilter is a noise-only decode lower bound; overlapping
                # interference is checked again when the frame finishes.
                if p_rx >= self.noise_power_w * self.snr_th_lin:
                    rr.rx_locked_tx = tx
                    rr.rx_locked_pkt = pkt_ref
                    rr.rx_locked_is_ack = is_ack
                    rr.rx_locked_pkt_id = pkt_id
                    rr.rx_corrupted = False
                    rr.rx_sig_w = p_rx
                    rr.rx_max_interf_w = self._compute_interference_at(rx,exclude_tx=tx,channel_id=r.tx_channel_id)
            else:
                # Mid-packet interferer! Update worst-case interference on existing RX lock
                interf = self._compute_interference_at(rx, exclude_tx=rr.rx_locked_tx,
                                                       channel_id=self.radios[rr.rx_locked_tx].tx_channel_id)
                if interf > rr.rx_max_interf_w:
                    rr.rx_max_interf_w = interf


    def _refresh_carried_rx_locks(self) -> None:
        for rx, lock in enumerate(self.radios):
            tx = lock.rx_locked_tx
            if tx < 0:
                continue
            if not self.radio_alive[rx] or not self.radio_alive[tx]:
                lock.rx_locked_tx = -1
                lock.rx_locked_pkt = None
                lock.rx_corrupted = False
                lock.rx_sig_w = 0.0
                lock.rx_max_interf_w = 0.0
                continue
            # Match Warp block-fading at a window boundary: validate the old
            # block with its own peak interference, then sample the new block.
            prior_ok = lock.rx_sig_w >= (self.noise_power_w + lock.rx_max_interf_w) * self.snr_th_lin
            signal = self.radios[tx].tx_frame_power_w * self.chan_gain[tx, rx]
            interference = self._compute_interference_at(rx, exclude_tx=tx, channel_id=self.radios[tx].tx_channel_id)
            if not prior_ok or signal <= 0.0 or signal < (self.noise_power_w + interference) * self.snr_th_lin:
                # Leave a live lock in place until frame completion; no late capture.
                lock.rx_corrupted = True
            lock.rx_sig_w = signal
            lock.rx_max_interf_w = interference

    def _frame_airtime_us(self, tx: int) -> int:
        r = self.radios[tx]
        return TX_MAC_ACK_US if r.tx_is_ack else (r.active_pkt.tx_duration_us if r.active_pkt is not None else 0)

    def _finish_tx(self, tx: int) -> None:
        r = self.radios[tx]
        was_ack = r.tx_is_ack
        pkt = r.active_pkt
        ack_dst = r.tx_ack_dst
        ack_pkt_id = r.tx_pkt_id

        # Scheduler reconciles timing of an emission through window boundaries.
        self.step_tx_airtime_us[tx] += self._frame_airtime_us(tx)

        # Deliver to any radio locked onto tx whose SINR >= threshold
        for rx in range(self.radio_n):
            if rx == tx:
                continue
            rr = self.radios[rx]
            if rr.rx_locked_tx != tx:
                continue
            # Evaluate SINR with worst-case overlapping interference
            sinr = rr.rx_sig_w / (self.noise_power_w + rr.rx_max_interf_w)
            ok = (not rr.rx_corrupted) and (sinr >= self.snr_th_lin) and (self.chan_gain[tx, rx] > 0.0)
            if was_ack and self.force_drop_next_mac_ack_from == tx:
                ok = False
                self.force_drop_next_mac_ack_from = None
            # Clear RX lock
            rr.rx_locked_tx = -1
            rr.rx_locked_pkt = None
            rr.rx_corrupted = False

            if not ok:
                self.stats["sinr_drops"] += 1
                continue

            if was_ack:
                if rx == ack_dst and rr.mac_state == ST_WAIT_ACK and rr.tx_pkt_id == ack_pkt_id:
                    # Successful MAC ACK receipt!
                    self.stats["mac_ack_ok"] += 1
                    rr.active_pkt = None
                    rr.active_next_hop = -1
                    rr.retx_cnt = 0
                    rr.backoff_frozen = False
                    rr.backoff_rem_us = 0
                    rr.mac_state = ST_IDLE
                    rr.state_end_us = INF_TIME_US
            else:
                assert pkt is not None
                self._handle_rx_frame(rx=rx, prev_hop=tx, pkt=pkt)

        # Transition transmitter state
        if was_ack:
            r.ack_pend_dst = -1
            r.ack_pend_pkt_id = -1
            r.tx_is_ack = False
            r.mac_state = ST_IDLE
            r.state_end_us = INF_TIME_US
        else:
            assert pkt is not None
            if pkt.pkt_type == PKT_HELLO_DV:
                # Broadcast HELLO needs no MAC ACK
                r.active_pkt = None
                r.active_next_hop = -1
                r.retx_cnt = 0
                r.backoff_frozen = False
                r.mac_state = ST_IDLE
                r.state_end_us = INF_TIME_US
            else:
                r.mac_state = ST_WAIT_ACK
                r.state_end_us = self.sim_time_us + self.protocol.ack_timeout_us
