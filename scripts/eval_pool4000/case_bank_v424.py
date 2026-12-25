"""Build exact V424 GPU seed states in a child that exits before pool allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from baselines_clean.v419_actor_bank import _atomic_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def obtain_case_snapshot_v424(*, directory, seed, size, device, horizon,
                              architecture, e_max_j, battery_drain_enabled=False,
                              continuous_aoi_penalty_w=0.0, lambda_b=0.0, w_aoi=0.0):
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL
    key = dict(schema='V424_HOST_CASE_REQUEST_1', seed=seed, size=size,
        device=str(device), horizon=horizon, e_max_j=e_max_j,
        battery_drain_enabled=bool(battery_drain_enabled),
        continuous_aoi_penalty_w=float(continuous_aoi_penalty_w),
        lambda_b=float(lambda_b), w_aoi=float(w_aoi), protocol=PROTOCOL,
        evaluator_digest=evaluation_source_digest(),
        world_contract=architecture['world_contract'],
        scenario_contract=architecture['scenario_contract'])
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode()).hexdigest()
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    path = directory/f'cases_{digest[:24]}.pt'
    receipt = path.with_suffix('.json')
    if not path.exists() and not receipt.exists():
        request = path.with_suffix('.request.json')
        _atomic_json(request, key)
        command = [sys.executable, '-m', 'scripts.eval_pool4000.case_bank_v424',
                   '--request', str(request), '--output', str(path)]
        with path.with_suffix('.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not path.is_file() or not receipt.is_file():
        raise ValueError('Incomplete V424 case-bank cache; preserve it and use a new directory')
    saved = json.loads(receipt.read_text())
    if saved.get('key') != key or saved.get('sha256') != sha256_file(path):
        raise ValueError('V424 case-bank checksum/provenance mismatch')
    data = torch.load(path, map_location='cpu', weights_only=True)
    if (data.get('builder_pid') != saved.get('builder_pid')
            or data.get('v424_world_contract') != key['world_contract']
            or data.get('v424_scenario_contract') != key['scenario_contract']):
        raise ValueError('V424 case-bank builder/scenario identity mismatch')
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    key = json.loads(args.request.read_text())
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL, case_seeds
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32, _atomic_torch_save
    from baselines_clean.runtime_v424 import make_world_v424, close_world_v424
    from baselines_clean.provenance_v424 import world_contract_v424
    from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
    from scripts.eval_pool4000.bank_transfer_v421 import capture_bank_snapshot
    if (key.get('schema') != 'V424_HOST_CASE_REQUEST_1' or key.get('protocol') != PROTOCOL
            or key.get('evaluator_digest') != evaluation_source_digest()
            or type(key.get('size')) is not int or key['size'] < 1
            or type(key.get('horizon')) is not int or key['horizon'] < 1):
        raise ValueError('Invalid V424 case-bank source/protocol/budget')
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Refusing to overwrite a V424 case bank')
    configure_strict_fp32(); torch.set_num_threads(1)
    device = torch.device(key['device'])
    if device.type == 'cuda': torch.cuda.set_device(device)
    def make(count):
        return make_world_v424(num_envs=count, horizon=key['horizon'], device=device,
                               seed=key['seed'], e_max_j=key['e_max_j'],
                               battery_drain_enabled=bool(key.get('battery_drain_enabled', False)),
                               continuous_aoi_penalty_w=float(key.get('continuous_aoi_penalty_w', 0.0)),
                               lambda_b=float(key.get('lambda_b', 0.0)),
                               w_aoi=float(key.get('w_aoi', 0.0)))
    bank = reference = None
    try:
        bank = make(key['size']); reference = make(1)
        if (world_contract_v424(bank.world) != key['world_contract']
                or bank._scenario_rule_v424.contract != key['scenario_contract']):
            raise ValueError('V424 case-bank scientific world differs from training')
        identity = prepare_independent_seed_bank(bank, reference,
                                                  case_seeds(key['seed'], key['size']))
        data = capture_bank_snapshot(bank, identity=identity)
        data.update(builder_pid=os.getpid(), v424_world_contract=key['world_contract'],
                    v424_scenario_contract=key['scenario_contract'])
        _atomic_torch_save(data, args.output)
        _atomic_json(args.output.with_suffix('.json'), dict(key=key, builder_pid=os.getpid(),
            sha256=sha256_file(args.output), gpu_process_exits_after_build=True))
    finally:
        if bank is not None:
            from scripts.eval_pool4000.seeded_worlds_v421 import IndependentSensorLaunch
            if isinstance(bank.world._launch, IndependentSensorLaunch):
                bank.world._launch = bank.world._launch.original
            close_world_v424(bank)
        if reference is not None: close_world_v424(reference)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
