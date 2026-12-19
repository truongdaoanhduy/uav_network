"""Preserve V424 state exactly while the reference builder exits before the pool."""
import json
import os
import torch


def test_isolated_case_bank_restores_exact_v424_buffers_and_rejects_tampering(tmp_path):
    from baselines_clean.runtime_v424 import make_world_v424, close_world_v424
    from baselines_clean.provenance_v424 import world_contract_v424
    from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
    from scripts.eval_pool4000.seed_metadata_v421 import case_seeds
    from scripts.eval_pool4000.bank_transfer_v421 import capture_bank_snapshot, restore_bank_snapshot
    from scripts.eval_pool4000.case_bank_v424 import obtain_case_snapshot_v424
    from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
    import pytest

    seed = 1_000_000_044
    def make(n):
        return make_world_v424(num_envs=n, horizon=8, device='cpu', seed=seed, e_max_j=220000.)
    bank, reference = make(2), make(1)
    pool = None
    try:
        architecture = dict(world_contract=world_contract_v424(bank.world),
                            scenario_contract=bank._scenario_rule_v424.contract)
        identity = prepare_independent_seed_bank(bank, reference, case_seeds(seed, 2))
        expected = capture_bank_snapshot(bank, identity=identity)
        bank.world._launch = bank.world._launch.original
        close_world_v424(bank); close_world_v424(reference)
        snapshot = obtain_case_snapshot_v424(directory=tmp_path/'cases', seed=seed,
            size=2, device='cpu', horizon=8, architecture=architecture, e_max_j=220000.)
        assert snapshot['builder_pid'] != os.getpid()
        assert snapshot['identity']['case_map_sha256'] == identity['case_map_sha256']
        for key, value in expected['array_payloads'].items():
            assert torch.equal(snapshot['array_payloads'][key], value), key
        pool = make(4)
        restored = restore_bank_snapshot(pool, snapshot)
        assert restored['case_map_sha256'] == identity['case_map_sha256']
        for key, value in snapshot['array_payloads'].items():
            actual = pool.wp.to_torch(world_arrays(pool.world)[key])
            if key == 'world/legal':
                assert torch.equal(actual, value), key
            else:
                assert torch.equal(actual, value.repeat(2, *([1]*(value.ndim-1)))), key
        pool.world._launch = pool.world._launch.original
        close_world_v424(pool); pool = None
        receipt = next(p for p in (tmp_path/'cases').glob('cases_*.json')
                       if not p.name.endswith('.request.json'))
        data = json.loads(receipt.read_text()); data['key']['horizon'] = 9
        receipt.write_text(json.dumps(data))
        with pytest.raises(ValueError, match='provenance|checksum'):
            obtain_case_snapshot_v424(directory=tmp_path/'cases', seed=seed,
                size=2, device='cpu', horizon=8, architecture=architecture, e_max_j=220000.)
    finally:
        if pool is not None:
            if hasattr(pool.world._launch, 'original'):
                pool.world._launch = pool.world._launch.original
            close_world_v424(pool)
