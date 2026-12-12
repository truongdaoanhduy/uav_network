"""V366 V365 opt-in CLI and real world end-to-end integration regression tests."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def test_v365_direct_cli_help_without_py_path_works_like_v364():
    """Bare `python scripts/gpu/...py` must bootstrap its own local source paths."""
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    run=subprocess.run(
        [sys.executable,'scripts/gpu/train_one_hop_power_v365.py','--help'],
        cwd=ROOT,env=env,text=True,capture_output=True,timeout=25,
    )
    assert run.returncode==0,(run.returncode,run.stderr[-2000:])
    assert '--power-mode' in run.stdout
    assert '--config' in run.stdout


def test_v365_config_rejects_claimed_routing_mode_that_runtime_does_not_implement(tmp_path):
    """An edited JSON must never claim AODV while the Warp runtime remains DSDV."""
    import json
    import pytest
    from scripts.gpu.train_one_hop_power_v365 import load_pilot_config_v365

    raw=json.loads((ROOT/'configs/v365_optional_hop_power.json').read_text())
    raw['enabled']=True
    raw['routing_control_plane']='aodv_no_dsdv'
    path=tmp_path/'misleading_routing.json'
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='routing_control_plane'):
        load_pilot_config_v365(path)


def test_v365_config_rejects_claimed_action_abi_that_runtime_does_not_implement(tmp_path):
    """Changing a JSON description cannot silently change the trained action ABI."""
    import json
    import pytest
    from scripts.gpu.train_one_hop_power_v365 import load_pilot_config_v365

    raw=json.loads((ROOT/'configs/v365_optional_hop_power.json').read_text())
    raw['enabled']=True
    raw['actor_action']='packet_level_route_and_channel_with_11dims'
    path=tmp_path/'misleading_action.json'
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='actor_action'):
        load_pilot_config_v365(path)


def test_v365_matches_all_v364_scenario_configuration_and_network_layout():
    """Guard against future accidental scenario drift in an optional algorithm."""
    from dataclasses import asdict
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345

    opts=dict(envs=2,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
    baseline=make_radio_energy_world_v345(**opts)
    trial=make_one_hop_world_v365(**opts)
    # D2-07 preserves a legacy recrossing ablation in this factory. Name that
    # one intended default difference, then compare with explicit same settings.
    base_params,trial_params=asdict(baseline.params),asdict(trial.params)
    assert {k:(v,trial_params[k]) for k,v in base_params.items() if v!=trial_params[k]} == {
        'zhang_once_per_cell_v387':(True,False)}
    trial=make_one_hop_world_v365(**opts,zhang_once_per_cell_v387=True)
    assert asdict(baseline.params)==asdict(trial.params)
    assert baseline.network.data.keys()==trial.network.data.keys()
    for key,array in baseline.network.data.items():
        assert array.shape==trial.network.data[key].shape,key


def test_v365_silent_and_direct_gcs_keep_all_shared_v364_packet_state_equal():
    """Identical actions must behave identically when no extra relay is needed."""
    import numpy as np
    import torch
    import warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_mask_v365
    from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345

    checks=('stats_gcs','stats_peer','stats_e2e','stats_mac_ack','stats_retry',
            'stats_drop','stats_control_generated_v312','gcs_max_gain_v364',
            'peer_max_gain_v364','tx_airtime','hello_extra_energy_j',
            'data_extra_energy_j','radio_listen_energy_j','q_count',
            'route_hop','route_dist','ledger_pos','ledger_neg','ledger_gen')
    for recipient in (0,7):
        opts=dict(envs=2,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
        base=make_radio_energy_world_v345(**opts)
        trial=make_one_hop_world_v365(**opts)
        xy=wp.from_torch(torch.zeros((2,6,2),dtype=torch.float32))
        dst_tensor=torch.zeros((2,6),dtype=torch.int32)
        dst=wp.from_torch(dst_tensor)
        power=torch.full((2,6),.3)
        for step in range(4):
            if recipient==7 and step>0:
                assert bool(hop_mask_v365(trial)[:,:,7].all())
                dst_tensor[:]=7
            base.step_radio_power(xy,dst,power,power)
            trial.step_radio_power(xy,dst,power,power)
            for field in checks:
                np.testing.assert_array_equal(
                    base.network.data[field].numpy(),trial.network.data[field].numpy(),
                    err_msg=f'Parity failed for {field}, recipient={recipient}, step={step}',
                )
            for field in ('positions','battery','reward','episode_step','done'):
                np.testing.assert_array_equal(
                    base.buffers[field].numpy(),trial.buffers[field].numpy(),
                    err_msg=f'World parity failed for {field}, recipient={recipient}, step={step}',
                )


def test_v365_bare_cli_real_cpu_pilot_and_fail_closed_disabled_config(tmp_path):
    """Exercise actual main() and output JSON, not only the import or --help."""
    import json
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    enabled=json.loads((ROOT/'configs/v365_optional_hop_power.json').read_text())
    enabled.update(enabled=True,envs=2,steps=2,batch_size=4,
                   learning_starts=0,updates_per_step=0,power_mode='fixed_100mw')
    config=tmp_path/'enabled.json';config.write_text(json.dumps(enabled))
    output=tmp_path/'result.json'
    args=[sys.executable,'scripts/gpu/train_one_hop_power_v365.py',
          '--config',str(config),'--output',str(output)]
    ok=subprocess.run(args,cwd=ROOT,env=env,text=True,capture_output=True,timeout=40)
    assert ok.returncode==0,ok.stderr[-2000:]
    result=json.loads(output.read_text())
    assert result['worlds']==2 and result['steps']==2 and result['training_updates']==0
    assert abs(result['mean_p_hello_w']-.1)<1e-6
    assert abs(result['mean_p_data_w']-.1)<1e-6
    disabled=subprocess.run(
        [sys.executable,'scripts/gpu/train_one_hop_power_v365.py',
         '--config','configs/v365_optional_hop_power.json'],
        cwd=ROOT,env=env,text=True,capture_output=True,timeout=40,
    )
    assert disabled.returncode!=0
    assert 'opt-in config disabled' in disabled.stderr
