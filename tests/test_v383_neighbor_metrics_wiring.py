from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

def test_training_result_contains_real_protocol_specific_packet_metrics():
    r=run_one_hop_cpu_v365(envs=1,steps=4,batch_size=2,learning_starts=1,
        replay_capacity=16,hello_frame_bytes=82,neighbor82_v377=True)
    assert r['neighbor82_gcs_metrics']['routing_mode']=='neighbor82'
    prod=r['neighbor82_production_metrics']
    assert prod['contract']=='V381_NEIGHBOR82_ACTOR_SELECTED_GCS_PACKET_METRICS'
    assert prod['source_full_uavnetsim_equivalence_proven'] is False
    assert prod['all_at_stop_gcs_received']==r['gcs_packets']
