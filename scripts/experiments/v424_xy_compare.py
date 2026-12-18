"""Paired V424 MATD3 mapping study: same production budget and held-out maps."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--outer-steps', type=int, default=1000)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--profile', choices=('production','smoke'), default='production')
    args = p.parse_args(argv)
    if args.outer_steps < 1:
        p.error('Positive --outer-steps required')
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    for mapping in ('legacy_projected', 'radial_tanh'):
        folder = root/mapping
        if (folder/'complete_v424.json').exists():
            continue
        subprocess.run([sys.executable, '-m', 'scripts.presets.selected_v424', 'train',
            '--algo', 'matd3', '--device', args.device, '--profile', args.profile,
            '--xy-mapping', mapping, '--outer-steps', str(args.outer_steps),
            '--checkpoint-dir', str(folder)], cwd=ROOT, check=True)
    from baselines_clean.v419_actor_bank import read_bank, _atomic_json, sha256_file
    from scripts.eval_pool4000.worker_v424 import evaluate_wave
    from scripts.v419_deferred_val100_test1000 import VAL_SEED, TEST_SEED, rank_validation
    from baselines_clean.unified_e2e_common_v414 import _baseline_source_digest
    arches=[]; banks=[]; snapshots=[]
    copies = root/'paired_actors'; copies.mkdir(exist_ok=True)
    for mapping in ('legacy_projected', 'radial_tanh'):
        folder = root/mapping/'actor_bank'
        bank = read_bank(folder); banks.append(bank)
        arch = json.loads((folder/'architecture_v424.json').read_text()); arches.append(arch)
        if arch['source_digest'] != _baseline_source_digest():
            raise ValueError('Paired run source differs; select a new output directory')
        if bank['final_step'] != args.outer_steps or arch['reduced_smoke'] != (args.profile == 'smoke'):
            raise ValueError('Existing paired training run has a different budget/profile')
        snap = dict(bank['snapshots'][-1]); snap['file'] = mapping+'.pt'
        snap['xy_mapping_v424'] = mapping
        shutil.copyfile(folder/bank['snapshots'][-1]['file'], copies/snap['file'])
        if sha256_file(copies/snap['file']) != snap['sha256']:
            raise ValueError('Paired actor copy hash mismatch')
        snapshots.append(snap)
    if arches[0]['initial_state'] != arches[1]['initial_state']:
        raise ValueError('Paired policy initialization or initial observations differ')
    if arches[0]['scenario_contract'] != arches[1]['scenario_contract']:
        raise ValueError('Paired scenarios differ')
    smoke = args.profile == 'smoke'
    validation = evaluate_wave(copies, banks[0], arches[0], snapshots, device=args.device,
        episodes=4 if smoke else 100, seed=VAL_SEED, smoke=smoke)
    winner = max(range(2), key=lambda i: rank_validation(validation[i]))
    heldout = evaluate_wave(copies, banks[0], arches[0], [snapshots[winner]], device=args.device,
        episodes=8 if smoke else 1000, seed=TEST_SEED, smoke=smoke)
    if validation[0]['case_map_sha256'] != validation[1]['case_map_sha256']:
        raise ValueError('Paired evaluation maps differ')
    report = dict(schema='V424_PAIRED_XY_COMPARISON_1', seed=44,
        outer_steps=args.outer_steps, profile=args.profile,
        initial_state=arches[0]['initial_state'],
        mappings=['legacy_projected','radial_tanh'],
        selected_mapping=['legacy_projected','radial_tanh'][winner], selection_used_heldout=False,
        validation=validation, heldout=heldout,
        limitation='Single training seed; short-run results do not establish convergence')
    _atomic_json(root/'comparison.json', report)
    print(json.dumps(dict(validation={mapping:validation[i]['metrics']['mean_gcs_true_targets']
        for i,mapping in enumerate(report['mappings'])}, selected=report['selected_mapping'],
        heldout=heldout[0]['metrics']['mean_gcs_true_targets'])), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
