"""Full-session resume must preserve the original run and its V424 identity."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import pytest
import torch
from scripts.presets.selected_v424 import main
import baselines_clean.training_v424 as training


def command(root, steps=12):
    return ['train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
            '--outer-steps', str(steps), '--checkpoint-dir', str(root),
            '--save-full-checkpoint']


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and not p.name.endswith('.lock')}


def interrupted(root, monkeypatch):
    factory = training.make_world_v424
    def stopping(**kwargs):
        env = factory(**kwargs)
        original = env.step
        ticks = [0]
        def step(*args, **kw):
            result = original(*args, **kw)
            ticks[0] += 1
            if ticks[0] == 6:
                os.kill(os.getpid(), signal.SIGTERM)
            return result
        env.step = step
        return env
    monkeypatch.setattr(training, 'make_world_v424', stopping)
    main(command(root))
    monkeypatch.setattr(training, 'make_world_v424', factory)


def check_output(root, steps):
    arch = json.loads((root/'actor_bank/architecture_v424.json').read_text())
    bank = json.loads((root/'actor_bank/manifest.json').read_text())
    report = json.loads((root/'complete_v424.json').read_text())
    state = torch.load(root/'session.pt', map_location='cpu', weights_only=False)
    assert arch['scenario_contract']['boundary_mode'] == 'hard'
    assert bank['complete']
    assert bank['final_step'] == state['step'] == report['vector_step'] == steps


def test_interrupted_checkpoint_can_resume_to_new_output_directory(tmp_path, monkeypatch):
    source, fork = tmp_path/'source', tmp_path/'fork'
    interrupted(source, monkeypatch)
    before = hashes(source)
    main(command(fork) + ['--resume-from', str(source/'session.pt')])
    assert hashes(source) == before
    check_output(fork, 12)


def test_finalized_output_is_immutable_when_resuming_earlier_checkpoint(tmp_path, monkeypatch):
    source = tmp_path/'source'
    interrupted(source, monkeypatch)
    shutil.copyfile(source/'session.pt', source/'earlier_interrupted.pt')
    main(command(source) + ['--resume-from', str(source/'session.pt')])
    before = hashes(source)
    main(command(source, 16) + ['--resume-from', str(source/'earlier_interrupted.pt')])
    assert hashes(source) == before
    forks = list(tmp_path.glob('source.resume_step00000006_*'))
    assert len(forks) == 1
    check_output(forks[0], 16)
    check_output(source, 12)
