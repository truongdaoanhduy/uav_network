"""Resolved model contracts for native checkpoints and evaluation snapshots.

Native files do not save external RNG, World or replay state. Exact session
resume belongs to the unified runner. Legacy actor-only files have no semantic
metadata; retain their documented tensor-only path with an explicit warning.
"""
from dataclasses import asdict
import warnings

ACTOR_SCHEMA = 1
ACTOR_FIELDS = {
    'num_agents', 'obs_dim', 'cont_dim', 'disc_dim', 'hidden_dims',
    'actor_hidden_dim', 'actor_num_blocks', 'expansion', 'c_shift',
    'share_actor', 'use_layer_norm', 'actor_feature_norm', 'use_obs_norm',
    'obs_norm_eps', 'obs_norm_clip', 'motion_dim', 'alive_obs_idx',
    'project_xy', 'xy_geometry', 'power_cap_w', 'p_min_w', 'p_max_w',
    'silent_idx', 'fixed_rf_power_w', 'actor_head_bound_max',
}
MODEL_FIELDS = ACTOR_FIELDS | {
    'share_critic', 'privileged_dim', 'critic_hidden_dim', 'critic_num_blocks',
    'num_atoms', 'v_min', 'v_max', 'use_reward_norm', 'reward_norm_g_max',
    'reward_norm_eps', 'gamma',
}
INIT_ONLY = {'preset', 'small_head_init', 'init_alpha_c', 'init_alpha_d', 'num_envs'}
# Fields added in V399 may be absent from a native V398 config. These are
# frozen V398 meanings, not defaults inferred from a future preset definition.
V398_ADDED_DEFAULTS = {
    'preset': 'vanilla', 'use_layer_norm': False, 'use_obs_norm': False,
    'use_reward_norm': False, 'critic_warmup_updates': 0, 'small_head_init': False,
    'pre_tanh_deadzone_tau': 0.0, 'obs_norm_eps': 1e-2, 'obs_norm_clip': 10.0,
    'reward_norm_g_max': 10.0, 'reward_norm_eps': 1e-8, 'num_envs': 1024,
    'actor_head_bound_max': 0.0, 'deterministic_c51': False,
}
CANONICAL_ADDED = {
    'preset', 'use_layer_norm', 'use_obs_norm', 'use_reward_norm',
    'critic_warmup_updates', 'small_head_init', 'obs_norm_eps', 'obs_norm_clip',
    'reward_norm_g_max', 'reward_norm_eps', 'num_envs',
}
V398_MIGRATION_FIELDS = {
    'MATD3Config': CANONICAL_ADDED | {'pre_tanh_deadzone_tau'},
    'MASACConfig': CANONICAL_ADDED,
    'FastMATD3SimbaV2Config': {'preset', 'actor_head_bound_max',
        'critic_warmup_updates', 'deterministic_c51', 'small_head_init'},
    'FlashMASACDistConfig': {'critic_warmup_updates', 'deterministic_c51'},
}
# V398's MATD3 loader also accepted earlier files without these two optional
# keys, explicitly interpreting them as False/0.0. Preserve that narrow legacy
# contract; a candidate with different semantics must still fail validation.
LEGACY_OPTIONAL_DEFAULTS = {
    'MATD3Config': {'actor_feature_norm': False, 'pre_tanh_l2_weight': 0.0},
}


def require_production_agent(agent):
    if getattr(agent, 'trial_spec', None) is not None:
        raise RuntimeError('audit trial cannot save/load a production checkpoint')


def effective_config(config):
    result = dict(config)
    for field in ('share_actor', 'share_critic'):
        if field in result:
            result[field] = bool(result.get('share_param', True) if result[field] is None else result[field])
    result.pop('share_param', None)
    return result


def _assert_equal(saved, current, fields, label):
    missing = sorted(k for k in fields if k not in saved)
    wrong = sorted(k for k in fields if k in saved and saved[k] != current[k])
    if missing or wrong:
        raise ValueError(f'{label} config mismatch: changed={wrong}, missing={missing}')


def actor_contract(agent):
    require_production_agent(agent)
    config = effective_config(asdict(agent.cfg))
    return dict(schema=ACTOR_SCHEMA, learner_class=type(agent).__name__,
        config={k: config[k] for k in sorted(ACTOR_FIELDS & config.keys())})


def validate_actor_snapshot(agent, snapshot):
    require_production_agent(agent)
    if not isinstance(snapshot, dict):
        raise ValueError('Actor snapshot must be a dictionary')
    saved = snapshot.get('_actor_contract')
    if saved is None:
        warnings.warn('Legacy actor snapshot has no semantic contract; only tensor compatibility is checked.',
            UserWarning, stacklevel=3)
        agent._last_actor_snapshot_contract_verified = False
    else:
        expected = actor_contract(agent)
        if not isinstance(saved, dict) or saved.get('schema') != ACTOR_SCHEMA:
            raise ValueError('Unsupported actor snapshot contract schema')
        if saved.get('learner_class') != expected['learner_class']:
            raise ValueError('Actor snapshot learner_class mismatch')
        if not isinstance(saved.get('config'), dict):
            raise ValueError('Actor snapshot missing resolved inference config')
        _assert_equal(saved['config'], expected['config'], expected['config'].keys(), 'Actor snapshot')
        if not isinstance(snapshot.get('actor'), dict):
            raise ValueError('Actor snapshot missing actor state')
    if agent.cfg.use_obs_norm and not isinstance(snapshot.get('obs_norm'), dict):
        raise ValueError('Actor snapshot missing required obs_norm state')
    agent._last_actor_snapshot_contract_verified = saved is not None


def validate_native_checkpoint(agent, checkpoint, *, load_optimizers=True):
    require_production_agent(agent)
    saved = checkpoint.get('config')
    if not isinstance(saved, dict):
        raise ValueError('Native checkpoint missing resolved config')
    if checkpoint.get('learner_class', type(agent).__name__) != type(agent).__name__:
        raise ValueError('Native checkpoint learner_class mismatch')
    current = asdict(agent.cfg)
    unknown = sorted(saved.keys() - current.keys())
    if unknown:
        raise ValueError(f'Native checkpoint has unsupported config fields: {unknown}')
    added = V398_MIGRATION_FIELDS[type(agent.cfg).__name__]
    migrated = dict(LEGACY_OPTIONAL_DEFAULTS.get(type(agent.cfg).__name__, {}))
    migrated.update({k: V398_ADDED_DEFAULTS[k] for k in added})
    migrated.update(saved)
    migrated, current = effective_config(migrated), effective_config(current)
    fields = (current.keys() - INIT_ONLY) if load_optimizers else (current.keys() & MODEL_FIELDS)
    _assert_equal(migrated, current, fields, 'Native checkpoint')
    required = ['model_state_dict', 'update_steps']
    if load_optimizers: required += ['actor_opt', 'critic_opt']
    missing = [k for k in required if k not in checkpoint]
    if missing:
        raise ValueError(f'Native checkpoint missing state: {missing}')
