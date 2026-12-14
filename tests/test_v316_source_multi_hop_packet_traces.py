"""Actual unmodified original UavNetSim SimPy vs production Warp PHY/MAC.

Topology: static A2A line, 1 DATA packet from node0, 1–6 hops,
matched per-node original Python MAC backoff draws through controlled GPU
SplitMix preimages, HELLO suppressed to isolate MAC, routing tables pinned.
This tests observable per-frame TX/ACK timestamps and GCS unique receipt;
does NOT claim whole-source MAC/PHY/DSDV parity on arbitrary traffic.
"""
import pytest
import warp as wp
from scripts.gpu.audit_v315_mac_traces import run_case

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])
