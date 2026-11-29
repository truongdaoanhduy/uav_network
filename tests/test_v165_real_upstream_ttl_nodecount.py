"""Original pinned SimPy UavNetSim-v2 TTL semantics depend on n_drones+1."""
import json
from pathlib import Path
import pytest

FIX=Path(__file__).resolve().parent/"fixtures/v165_upstream_ttl"

@pytest.mark.parametrize("silent,n_radios,acks,ttl_drops",[
    (0,2,2,3),(1,3,3,2),(2,4,4,1),
    (4,6,5,0),(5,7,5,0),(6,8,5,0)])
def test_real_upstream_ack_loss_nodecount_matrix(silent,n_radios,acks,ttl_drops):
    d=json.loads((FIX/f"upstream_ack_loss_silent_{silent}.json").read_text())
    assert d["upstream_commit"]=="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
    assert d["source_code_modified"] is False
    assert d["n_radios"]==n_radios and d["silent_radios"]==silent
    assert d["summary"]["data_tx"]==5
    assert d["summary"]["mac_ack_rx_succeeded"]==0
    assert d["summary"]["mac_ack_tx"]==acks
    drops=[e for e in d["timeline_packet_events"]
           if e["type"]=="packet_dropped" and e.get("reason")=="ttl_exceeded"]
    assert len(drops)==ttl_drops
