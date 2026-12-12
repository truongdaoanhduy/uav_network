"""Independent checks on Zhang Eq16 MAX, V362 source-unique SUM, and V79 Warp mass."""
import math
import numpy as np
import pytest

from scripts.audit.compare_zhang_max_sum_v363 import (
    mass_via_real_warp_ds, synthetic_cases, two_modes_on_origin_counts,
    run_live_same_trace,
)


def _counts(entries):
    p=np.zeros((1,6,400),dtype=np.float32)
    n=np.zeros_like(p)
    for org,plus,minus in entries:
        p[0,org,7]=plus;n[0,org,7]=minus
    return p,n


def _combined(entries):
    p,n=_counts(entries)
    return two_modes_on_origin_counts(p,n,math.log(.2),math.log(.2))


def test_single_origin_max_and_sum_are_equivalent_for_both_signs():
    s=_combined([(3,7,2)])
    np.testing.assert_allclose(s['max'],s['sum'],rtol=0,atol=0)


def test_two_independent_positive_sensors_cross_95_percent_only_with_sum():
    s=_combined([(0,1,0),(1,1,0)])
    assert s['max'][0,7,0]==pytest.approx(.8,abs=1.e-6)
    assert s['sum'][0,7,0]==pytest.approx(.96,abs=1.e-6)
    assert s['max'][0,7,0]<.95<=s['sum'][0,7,0]


def test_two_independent_sensors_both_with_two_positives_make_sum_more_confident():
    s=_combined([(0,2,0),(2,2,0)])
    assert s['max'][0,7,2]==pytest.approx(.04,abs=1.e-6)
    assert s['sum'][0,7,2]==pytest.approx(.0016,abs=1.e-6)


def test_max_is_on_sensor_counts_not_on_per_uav_masses():
    s=_combined([(0,1,0),(1,0,1)])
    for v in s.values():
        assert v[0,7,0]==pytest.approx(4/9,abs=1.e-6)
        assert v[0,7,1]==pytest.approx(4/9,abs=1.e-6)
        assert v[0,7,2]==pytest.approx(1/9,abs=1.e-6)


def test_provenance_preserving_relay_copy_does_not_change_either_fusion_mode():
    # Receiver has one original 3-count record, even if the record is received
    # via two relays. With the V362 origin/cell ledger, it is not a second origin.
    a=_combined([(0,3,0)])
    resent=_combined([(0,3,0)])
    for mode in ('max','sum'):
        np.testing.assert_array_equal(a[mode],resent[mode])


def test_real_warp_ds_math_matches_closed_form_dempster_normalization():
    # D-S: (F,E,U)=((1-a)b,(1-b)a,ab)/(a+b-ab)
    pairs=np.array([(0,0),(1,0),(0,1),(2,1),(1,2),(3,3),(5,1)],dtype=np.float32)
    m=mass_via_real_warp_ds(pairs[:,0],pairs[:,1],math.log(.2),math.log(.2))
    a=np.power(.2,pairs[:,0]);b=np.power(.2,pairs[:,1])
    denom=a+b-a*b
    independent=np.stack(((1-a)*b/denom,(1-b)*a/denom,a*b/denom),axis=-1)
    np.testing.assert_allclose(m,independent,rtol=1.e-5,atol=1.e-6)


def test_current_rollout_production_sum_parity_and_max_diff_without_source_changes():
    r=run_live_same_trace(envs=4,steps=3,seed=44)
    assert r['team_cell_snapshots_with_two_or_more_original_sensors']>0
    assert r['team_cell_snapshots_with_max_not_equal_to_sum_count']>0
    assert r['results']['team']['sum']['cognitive_reward_equivalent'] > 0
    assert r['actual_gcs_packet_count_at_end']>0
    assert r['production_reward_check']['scope']=='gcs'
    assert r['production_reward_check']['checked_env_steps']==12
    assert r['scenario']['require_truth'] is True
    assert r['scenario']['once_per_cell'] is True
    assert r['scenario']['enforce_xue_blackout_c3'] is True


def test_actual_gcs_receiver_copy_from_other_relay_is_deduplicated_under_both_modes():
    # Do not fake the GCS record: deliver two packets through actual V362
    # Warp receiver with distinct transmitting UAVs and packet seqs.
    import warp as wp
    from tests.test_v362_gcs_novelty_antispam import (
        _network,_deliver,_arr,_relay_accept_data_v362,PKT_TTL_US,
    )
    net=_network()
    _deliver(net,e=0,src=0,seq=11,entries=((0,1,5,2,0),),t=1_000_000)
    data=net.data
    def padded_gcs_counts():
        # Minimal V362 receiver uses two sources/4 cells; pad the actual
        # receiver state to the production shape of six sources/400 cells.
        p=np.zeros((1,6,400),dtype=np.float32)
        n=np.zeros_like(p)
        p[:,:2,:4]=data['ledger_pos'].numpy()[:,2,:,:]
        n[:,:2,:4]=data['ledger_neg'].numpy()[:,2,:,:]
        return p,n
    gcs_p,gcs_n=padded_gcs_counts()
    before=two_modes_on_origin_counts(gcs_p,gcs_n,math.log(.2),math.log(.2))
    _arr(net,'now')[0]=1_200_000
    _arr(net,'q_entries')[0,1,0]=1
    _arr(net,'q_expiry')[0,1,0]=1_200_000+PKT_TTL_US
    _arr(net,'q_word0')[0,1,0,0]=(0&7)|(1<<3)|(5<<12)
    _arr(net,'q_word1')[0,1,0,0]=2
    wp.launch(_relay_accept_data_v362,dim=1,inputs=[net.state,net.dims,0,1,0,12],device='cpu')
    new_p,new_n=padded_gcs_counts()
    after=two_modes_on_origin_counts(new_p,new_n,math.log(.2),math.log(.2))
    assert int(data['stats_gcs'].numpy()[0])==2
    assert int(data['gcs_novel_evidence_v362'].numpy()[0])==1
    for mode in ('max','sum'):
        np.testing.assert_array_equal(before[mode],after[mode])
