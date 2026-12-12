"""Scientific reward ablation cannot be ranked by raw reward or offered demand."""
import pytest
from scripts.gpu.analyze_reward_ablation_v394 import pareto_front_v394


def _arm(name,rx,pdr,retx,ack_fail,radio):
    return dict(arm=name,gcs_packets=rx,gcs_delivery_fraction_at_cutoff=pdr,
                mac_actual_retransmit_starts_v393=retx,ack_phy_fail=ack_fail,
                radio_energy_j=radio)


def test_non_dominated_tradeoffs_not_one_reward_max():
    arms=[_arm('more_rx',110,.80,30,3,5.),
          _arm('balanced',100,.93,20,2,4.),
          _arm('dominated',80,.75,40,4,6.)]
    names={x['arm'] for x in pareto_front_v394(arms)}
    assert names=={'more_rx','balanced'}


def test_reject_undefined_cutoff_pdr_in_pareto():
    arms=[_arm('undetermined',0,None,0,0,0.)]
    with pytest.raises(ValueError,match='PDR'):
        pareto_front_v394(arms)


def test_exact_duplicates_are_both_pareto_not_order_sensitive():
    arms=[_arm('a',100,.9,10,2,4.),_arm('b',100,.9,10,2,4.)]
    assert len(pareto_front_v394(arms))==2
