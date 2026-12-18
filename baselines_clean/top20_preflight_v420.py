"""Read-only validation of Top20 manifests and embedded checkpoint bytes."""
import hashlib
import re

SCHEMA = 'V419_TOP20_TRAINING_ACTORS_1'


def checkpoint_top20_metadata(ckpt):
    """Derive the expected bank contract from the already-checked run contract."""
    config = ckpt['experiment_contract']
    actor = dict(schema='V419_DEFERRED_ACTOR_BANK_1', algo=config['algo'],
                 seed=config['seed'], train_envs=config['num_envs'],
                 stride=config['actor_snapshot_every'], horizon=config['horizon'],
                 obs_dim=ckpt['obs_dim'], cont_dim=config['cont_dim'],
                 disc_dim=config['disc_dim'], tau=config['tau'],
                 xy_geometry=config['xy_geometry'], share_param=config['share_param'],
                 source_digest=ckpt['baseline_source_sha256'])
    if float(config.get('pre_tanh_reg',0.))>0:actor['pre_tanh_reg']=float(config['pre_tanh_reg'])
    if config.get('contact_rule','v420')!='v420':actor['contact_rule']=config['contact_rule']
    return dict(schema=SCHEMA, capacity=20, min_episodes=config['top20_min_episodes'],
                actor_meta=actor, rank_policy='V419_SIX_METRICS_MISSION_FIRST_1',
                visibility='selection_only_no_wandb_plots')


def _counter(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('Invalid Top20 ' + name)
    return value


def validate_manifest(bank, *, require_complete=False):
    from baselines_clean.v419_top20_training import rank_training
    if not isinstance(bank, dict) or bank.get('schema') != SCHEMA or bank.get('capacity') != 20:
        raise ValueError('Invalid top20 bank schema/capacity')
    if type(bank.get('complete')) is not bool or (require_complete and not bank['complete']):
        raise ValueError('Top20 training bank incomplete/invalid')
    last = _counter(bank.get('last_considered_step'), 'last step')
    _counter(bank.get('min_episodes'), 'minimum episodes', 1)
    if bank['complete']:
        if _counter(bank.get('final_step'), 'final step') < last:
            raise ValueError('Top20 final step predates training')
    elif bank.get('final_step') is not None:
        raise ValueError('Incomplete Top20 has a final step')
    entries = bank.get('candidates')
    if not isinstance(entries, list) or len(entries) > 20:
        raise ValueError('Top20 candidate count exceeds capacity')
    steps, scores = [], []
    for entry in entries:
        if not isinstance(entry, dict): raise ValueError('Invalid Top20 candidate')
        step = _counter(entry.get('vector_step'), 'candidate step', 1)
        if step > last: raise ValueError('Top20 candidate from future step')
        if entry.get('file') != f'top20_step{step:08d}.pt':
            raise ValueError('Top20 file naming mismatch')
        _counter(entry.get('bytes'), 'snapshot bytes', 1)
        if not isinstance(entry.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', entry['sha256']):
            raise ValueError('Invalid Top20 snapshot digest')
        try: score = rank_training(entry['window_metrics'], step)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError('Invalid Top20 window metrics') from exc
        steps.append(step); scores.append(score)
    if len(set(steps)) != len(steps): raise ValueError('Repeated top20 candidate step')
    if scores != sorted(scores, reverse=True): raise ValueError('Top20 manifest rank order not verified')


def validate_top20_state(state, *, start_step, expected_meta=None):
    if not isinstance(state, dict) or state.get('schema') != SCHEMA:
        raise ValueError('Top20 checkpoint metadata/schema mismatch')
    meta, incoming = state.get('meta'), state.get('manifest')
    if not isinstance(meta, dict) or (expected_meta is not None and meta != expected_meta):
        raise ValueError('Top20 checkpoint metadata/schema mismatch')
    validate_manifest(incoming)
    if any(incoming.get(key) != value for key, value in meta.items()):
        raise ValueError('Top20 checkpoint manifest metadata mismatch')
    if incoming['complete'] or incoming['last_considered_step'] > start_step:
        raise ValueError('Cannot resume a finalized/future Top20 checkpoint')
    files = state.get('files')
    if not isinstance(files, dict) or set(files) != {entry['file'] for entry in incoming['candidates']}:
        raise ValueError('Top20 full checkpoint missing winning Actor bytes')
    for entry in incoming['candidates']:
        payload = files[entry['file']]
        if (not isinstance(payload, bytes) or len(payload) != entry['bytes']
                or hashlib.sha256(payload).hexdigest() != entry['sha256']):
            raise ValueError('Corrupted Top20 checkpoint Actor bytes')
