"""V174 observability and one-4096-world 100-lane checkpoint group contracts."""
from __future__ import annotations
import importlib
import json
from pathlib import Path
import pytest


def test_checkpoint_pool_4096_assignments_no_overlap():
    from scripts.gpu.v174_checkpoint_pool import plan_waves
    fake=[Path(f'checkpoint_{i:03d}.pt') for i in range(1,42)]
    waves=plan_waves(fake,capacity=4096,group_size=100)
    assert len(waves)==1
    groups=waves[0]
    assert len(groups)==41
    assert (groups[0].start,groups[0].end,groups[0].checkpoint)==(0,100,fake[0])
    assert (groups[1].start,groups[1].end,groups[1].checkpoint)==(100,200,fake[1])
    assert (groups[39].start,groups[39].end)==(3900,4000)
    assert (groups[40].start,groups[40].end)==(4000,4096)
    assert [i for g in groups for i in range(g.start,g.end)]==list(range(4096))


def test_pool_5_models_uses_500_slots_no_fake_4096_episodes():
    from scripts.gpu.v174_checkpoint_pool import plan_waves
    fake=[Path(f'model_{i}.pt') for i in range(5)]
    waves=plan_waves(fake,capacity=4096,group_size=100)
    assert len(waves)==1 and len(waves[0])==5
    assert sum(g.end-g.start for g in waves[0])==500
    assert waves[0][-1].end==500


def test_pool_more_than_capacity_split_waves_not_repeat_or_drop():
    from scripts.gpu.v174_checkpoint_pool import plan_waves
    fake=[Path(f'model_{i}.pt') for i in range(85)]
    waves=plan_waves(fake,capacity=4096,group_size=100)
    assert [len(w) for w in waves]==[41,41,3]
    assert [g.checkpoint for wave in waves for g in wave]==fake
    assert all(max(g.end for g in w)<=4096 for w in waves)


def test_pool_invalid_sizes_fail_closed():
    from scripts.gpu.v174_checkpoint_pool import plan_waves
    with pytest.raises(ValueError):plan_waves([],capacity=4096,group_size=100)
    with pytest.raises(ValueError):plan_waves([Path('a.pt')],capacity=0,group_size=100)
    with pytest.raises(ValueError):plan_waves([Path('a.pt')],capacity=4096,group_size=0)
    with pytest.raises(ValueError):plan_waves([Path('a.pt')],capacity=99,group_size=100)
    with pytest.raises(ValueError):plan_waves([Path('a.pt'),Path('a.pt')],capacity=4096,group_size=100)


def test_nvidia_smi_parse_all_gpu_peak_and_no_fabricated_cpu():
    from scripts.gpu.v174_resource_sampler import parse_nvidia_smi, ResourcePeaks
    data='0, NVIDIA GeForce RTX 3060, GPU-aa, 2372, 12288, 67\n1, RTX 4090, GPU-bb, 9888, 24564, 99\n'
    values=parse_nvidia_smi(data)
    assert [r['index'] for r in values]==[0,1]
    assert [r['memory_used_mib'] for r in values]==[2372.0,9888.0]
    peak=ResourcePeaks()
    peak.add_gpu(values)
    peak.add_gpu(parse_nvidia_smi('0, NVIDIA GeForce RTX 3060, GPU-aa, 2500, 12288, 20\n1, RTX 4090, GPU-bb, 8000, 24564, 25\n'))
    assert peak.gpu_peak[0]==2500.0 and peak.gpu_peak[1]==9888.0
    assert parse_nvidia_smi('')==[]
    with pytest.raises(ValueError):parse_nvidia_smi('0, Bad, GPU, NaN, 1000, 10')


def test_resources_wandb_flatten_and_hf_schema_consistent():
    from scripts.gpu.v174_tracking import metrics
    row={'vector_step':101,'true_transition_count':101*1024,'timestamp':123.0,
         'gpu':[{'index':0,'name':'NVIDIA','memory_used_mib':1000,
                 'vram_peak_observed_mib':1200,'memory_total_mib':12288,
                 'utilization_pct':62.0}],
         'process':{'cpu_pct_one_core_100':128.3,'rss_mib':432.1,'peak_rss_mib':505.2},
         'host':{'cpu_pct':40.0,'ram_used_mib':8096,'ram_peak_observed_mib':11000}}
    d=metrics('resources',row,1024)
    assert d['time/true_transitions']==103424
    assert d['resources/gpu_0/vram_peak_observed_mib']==1200
    assert d['resources/process/peak_rss_mib']==505.2
    assert d['resources/host/ram_peak_observed_mib']==11000
    assert 'resources/gpu_1/vram_peak_observed_mib' not in d
    with pytest.raises(ValueError):metrics('resources',{**row,'true_transition_count':1},1024)


def test_tracker_prior_mapping_kept_and_resources_new_stream():
    from scripts.gpu import v174_tracking as tracking
    prior=importlib.import_module('scripts.gpu.v151_tracking')
    assert 'resources' in tracking.STREAMS
    assert tracking.metrics('progress',{'vector_step':3,'true_transition_count':24,
        'mean_reward':-1.4},8)['train/step_environment_reward_mean']==-1.4
    assert prior.metrics('progress',{'vector_step':3,'true_transition_count':24,
        'mean_reward':-1.4},8)['train/step_environment_reward_mean']==-1.4


def test_process_ram_peak_parse_and_host_memory(tmp_path):
    from scripts.gpu.v174_resource_sampler import parse_proc_status,parse_meminfo
    proc='Name:\tpython\nVmRSS:\t 5000 kB\nVmHWM:\t 9000 kB\n'
    host='MemTotal: 64000000 kB\nMemAvailable: 44000000 kB\n'
    assert parse_proc_status(proc)=={'rss_mib':5000/1024,'peak_rss_mib':9000/1024}
    assert parse_meminfo(host)['ram_used_mib']==(64000000-44000000)/1024


def test_v174_100_episode_validation_and_4096_final_test_dryrun():
    from scripts.gpu.v174_observability_launch import parse_args,plan
    from pathlib import Path
    args=parse_args(['--offline-ok','--algorithm','both',
                     '--episodes','2000','--eval-episodes','4096'])
    assert args.validation_every_episodes==100
    assert args.keep_snapshots==20
    assert args.validation_episodes==100 and args.eval_episodes==4096
    d=plan(args,'masac',Path('/tmp/synthetic_v174'), 'v174dryrun44')
    cmd=d['training_command']
    assert cmd[cmd.index('--validation-every-episodes')+1]=='100'
    assert cmd[cmd.index('--keep-model-snapshots')+1]=='20'
    assert cmd[cmd.index('--eval-episodes')+1]=='4096'
    assert cmd[cmd.index('--lr-schedule')+1]=='constant'
    assert '--v149-per-agent-alpha' not in cmd
    assert d['tracking_command'][1].endswith('/v174_tracking.py')


def test_resource_peak_summary_is_max_and_all_gpus(tmp_path):
    from scripts.gpu.v174_tracking import ResourceMirror
    class FakeWandB:
        def __init__(self):self.summary={}
    p=tmp_path/'result.json'
    p.with_suffix('.resource_summary.json').write_text(json.dumps({
        'gpu_peak_observed_mib':{'0':2500.0,'1':9888.0},
        'process_rss_peak_mib':861.4,
        'host_ram_peak_observed_mib':58798.8,
        'samples':57,'gpu_poll_errors':0,
    }))
    obj=ResourceMirror.__new__(ResourceMirror)
    obj.wandb=FakeWandB();obj.result=p
    obj.publish_peak_summary()
    assert obj.wandb.summary['resources/gpu_0/vram_peak_observed_mib']==2500
    assert obj.wandb.summary['resources/gpu_1/vram_peak_observed_mib']==9888
    assert obj.wandb.summary['resources/process/peak_rss_mib']==861.4
    assert obj.wandb.summary['resources/sample_count']==57
    # No summary marker: no invented peak.
    p.with_suffix('.resource_summary.json').unlink()
    obj.wandb=FakeWandB()
    obj.publish_peak_summary()
    assert obj.wandb.summary=={}

def test_train_episode_axis_is_from_real_completed_count():
    from scripts.gpu.v174_tracking import metrics
    row={'vector_step':100,'true_transition_count':102400,
         'training_episodes_completed':37,'mean_reward':-2.0}
    d=metrics('progress',row,1024)
    assert d['time/train_episodes']==37
    assert d['time/true_transitions']==102400
    assert d['train/step_environment_reward_mean']==-2
    assert 'time/train_episodes' not in metrics('progress',{
        'vector_step':100,'true_transition_count':102400,
        'mean_reward':-2.0},1024)
