from dataclasses import replace
from scripts.gpu import train_one_hop_power_v365 as trainer

def test_completed_episode_metrics_survive_auto_reset(monkeypatch):
    factory=trainer.make_one_hop_world_v365
    def short(**kw):
        w=factory(**kw)
        w.params=replace(w.params,horizon=2)
        return w
    monkeypatch.setattr(trainer,'make_one_hop_world_v365',short)
    out=trainer.run_one_hop_cpu_v365(envs=1,steps=4,batch_size=2,
        replay_capacity=16,updates_per_step=0,power_mode='fixed_100mw',hello_frame_bytes=82,neighbor82_v377=True)
    m=out['completed_episode_metrics']
    assert m['episodes']==2
    assert m['mean_length_steps']==2.0
    assert m['termination_reasons']=={'8':2}
    assert len(m['recent_episodes'])==2
    assert all(x['length_steps']==2 for x in m['recent_episodes'])
    assert [x['episode_id'] for x in m['recent_episodes']]==[1,2]
    assert sum(x['return'] for x in m['recent_episodes'])==out['reward_total']
