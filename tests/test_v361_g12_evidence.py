"""G12 is partially CPU-verified; never infer CUDA or long-run readiness."""
from pathlib import Path
import hashlib
import json
import math
import subprocess

ROOT=Path(__file__).resolve().parents[1]
V361_FROZEN_COMMIT='107d965fbdcde836d2a01365b3fffb8a93d85659'


def _historical_v361_source_sha(filename):
    # V361 benchmark JSON is archival evidence tied to the V361 source,
    # NOT a claim that subsequent revisions still run the same reward MDP.
    blob=subprocess.check_output(['git','show',f'{V361_FROZEN_COMMIT}:{filename}'],cwd=ROOT)
    return hashlib.sha256(blob).hexdigest()
PROOF=ROOT/'docs/V361_INCREMENTAL_AUDIT_G12'


def _read(name):
    return json.loads((PROOF/name).read_text())


def test_two_distinct_seeds_1024env_real_b2048_u4_are_finite_and_reproducibly_pinned():
    for seed in (43,44):
        j=_read(f'cpu_1024_b2048_u4_seed{seed}.json')
        c=j['cpu']
        assert c['status']=='PASS_CPU_SAMPLE'
        assert (c['envs'],c['vector_steps'],c['transitions_generated'])==(1024,2,2048)
        assert c['seed']==seed and c['batch_size']==2048 and c['updates_per_step']==4
        assert c['actual_optimizer_updates']==4
        assert c['losses_finite'] and c['mac_overflow_worlds']==0
        assert c['gcs_delivered']>0 and c['peer_delivered']>0 and c['actual_hello_packets']>0
        assert math.isfinite(c['last_loss']['critic_loss'])
        assert c['last_loss']['data_power_tanh_saturation_fraction']>=0
        assert c['process_peak_rss_mib']>512 and c['wall_seconds']>0
        assert j['gpu_parity_status']=='BLOCKED_CUDA' and not c['cuda_parity_tested']
        assert j['g12_gate_status']=='PENDING' and not c['full_20k_training_completed']
        assert j['pilot_replay_capacity_transitions']==4096
        for filename,expected in j['production_sources_sha256'].items():
            assert _historical_v361_source_sha(filename)==expected


def test_replay_truncation_threshold_exercised_and_68_updates_still_finite():
    j=_read('cpu_256_s20_b1024_u4_seed44.json')
    c=j['cpu']
    assert (c['envs'],c['vector_steps'],c['transitions_generated'])==(256,20,5120)
    assert c['transitions_generated']>j['pilot_replay_capacity_transitions']
    assert c['actual_optimizer_updates']==68 and c['updates_per_step']==4
    assert c['losses_finite'] and c['mac_overflow_worlds']==0
    assert math.isfinite(float(c['last_loss']['data_power_pre_tanh_abs_mean']))
    assert not j['pilot_replay_supported_as_full_500k']


def test_byte_exact_500k_and_1m_memory_lower_bounds_are_not_marked_supported():
    j=_read('cpu_1024_b2048_u4_seed44.json')
    assert j['target_replay_500k']['minimum_fp32_payload_bytes']==2_428_000_000
    assert j['target_replay_1m']['minimum_fp32_payload_bytes']==4_856_000_000
    assert j['target_batch_2048']['minimum_fp32_payload_bytes']==2048*4856
    assert j['pilot_replay_supported_as_full_500k'] is False


def test_cpu_regression_is_from_fresh_process_and_cannot_prove_gpu():
    j=_read('cpu_g12_regression.json')
    assert j['status']=='PASS_CPU_REGRESSION_NOT_G12_LOCK'
    assert j['cuda_parity']=='BLOCKED_CUDA' and j['full_20k']=='NOT_TESTED'
    assert j['fresh_world'] and j['g12_status']=='PENDING'
    assert len(j['steps'])==4
    assert all(x['exit_code']==0 for x in j['steps'])
    assert '3 passed' in j['steps'][1]['stdout_tail']
    # This V361 JSON records the SHA of the V361 *historical* full-flow test,
    # not a requirement that all later releases keep an identical pytest file.
    assert _historical_v361_source_sha('tests/test_v353_full_flow_gate.py')==j['full_flow_source_sha256']


def test_manifest_lists_partial_sha_without_claiming_g12_locked():
    manifest=json.loads((ROOT/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    gate=next(g for g in manifest['gates'] if g['id']=='G12')
    assert gate['status']=='PENDING' and gate['locked_sha256']=={}
    assert gate['gpu_parity_status']=='BLOCKED_CUDA_DRIVER_UNAVAILABLE'
    assert gate['replay_500k_status']=='BLOCKED_BACKEND_PILOT_4096'
    assert gate['long_20k_training_status']=='NOT_TESTED'
    for relative,sha in gate['partial_cpu_evidence_sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==sha
