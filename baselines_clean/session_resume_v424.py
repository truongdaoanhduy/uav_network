"""V424 full-session restore, including the contact-aware Top20 contract."""
import math
import random
import numpy as np
import torch
from baselines_clean.unified_e2e_common_v414 import (
    FULL_CKPT_SCHEMA, _checkpoint_config, _baseline_source_digest,
)
from baselines_clean.checkpoint_runtime_v421 import validate_runtime_versions_v421
from baselines_clean.checkpoint_preflight_v416 import preflight_full_checkpoint_v416
from baselines_clean.top20_preflight_v420 import checkpoint_top20_metadata, validate_top20_state
from baselines_clean.checkpoint_v423 import validate_payload_v423, _apply


def resume_top20_state_v424(state, *, step, expected_meta):
    """Reopen only an exact final-step snapshot, in a detached in-memory manifest."""
    from baselines_clean.top20_preflight_v420 import validate_manifest
    incoming = state.get('manifest') if isinstance(state, dict) else None
    if isinstance(incoming, dict) and incoming.get('complete') is True:
        validate_manifest(incoming, require_complete=True)
        if incoming['final_step'] != step:
            raise ValueError('Finalized Top20 checkpoint step mismatch')
        state = dict(state, manifest=dict(incoming, complete=False, final_step=None))
    validate_top20_state(state, start_step=step, expected_meta=expected_meta)
    return state


def load_full_checkpoint_v424(path, *, args, agent, replay, env, device):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if (saved.get('schema') != FULL_CKPT_SCHEMA or saved.get('algo') != args.algo
            or saved.get('experiment_contract') != _checkpoint_config(args, args.seed)
            or saved.get('baseline_source_sha256') != _baseline_source_digest()):
        raise ValueError('V424 full-session experiment/source contract mismatch')
    if type(saved.get('step')) is not int or saved['step'] < 0:
        raise ValueError('V424 resume checkpoint step invalid')
    if args.outer_steps is not None and not saved['step'] < args.outer_steps:
        raise ValueError('V424 resume requires a later target step')
    validate_runtime_versions_v421(saved.get('runtime_versions_v421'), env)
    if bool(args.training_fig10_metrics) != (saved.get('training_fig10_state') is not None):
        raise ValueError('V424 resume Fig10 state mismatch')
    if bool(args.training_top20) != (saved.get('training_top20_state') is not None):
        raise ValueError('V424 resume Top20 state mismatch')
    target_eps = getattr(args, 'target_episodes', None)
    if target_eps is not None:
        fig10_state = saved.get('training_fig10_state')
        if not isinstance(fig10_state, dict):
            raise ValueError('V424 resume --target-episodes requires Fig10 state dict in checkpoint')
        saved_eps = fig10_state.get('total_episodes')
        if type(saved_eps) is not int or saved_eps < 0:
            raise ValueError('V424 resume Fig10 total_episodes invalid')
        if saved_eps >= int(target_eps):
            raise ValueError('V424 resume requires a higher --target-episodes than checkpoint')
    if saved.get('training_top20_state') is not None:
        expected = checkpoint_top20_metadata(saved)
        contact = saved['experiment_contract'].get('contact_rule', 'v420')
        if contact != 'v420':
            expected['actor_meta']['contact_rule'] = contact
        saved['training_top20_state'] = resume_top20_state_v424(
            saved['training_top20_state'], step=saved['step'], expected_meta=expected)
    # Retain the ancestor's world/replay/RNG validation without its historical
    # omission of contact_rule in the Top20 expected metadata.
    preflight = dict(saved, training_top20_state=None)
    preflight_full_checkpoint_v416(preflight, agent, replay, env, device)
    validate_payload_v423(agent, saved['agent_state'])
    total_updates = saved.get('total_updates')
    if type(total_updates) is not int or total_updates < 0:
        raise ValueError('V424 resume total_updates invalid')
    best_eval_return = saved.get('best_eval_return')
    if (not isinstance(best_eval_return, (int, float))
            or isinstance(best_eval_return, bool)
            or math.isnan(best_eval_return)
            or best_eval_return == float('inf')):
        raise ValueError('V424 resume best_eval_return invalid')
    if not isinstance(saved.get('obs'), torch.Tensor):
        raise ValueError('V424 resume obs tensor missing or invalid')
    rng = saved.get('rng_states')
    if (not isinstance(rng, dict)
            or 'python' not in rng or 'numpy' not in rng
            or not isinstance(rng.get('torch_cpu'), torch.Tensor)):
        raise ValueError('V424 resume rng_states missing or invalid')
    if (device.type == 'cuda') != (rng.get('torch_cuda') is not None):
        raise ValueError('V424 resume CUDA/CPU RNG device mismatch')
    if device.type == 'cuda' and not isinstance(rng.get('torch_cuda'), torch.Tensor):
        raise ValueError('V424 resume torch_cuda RNG tensor invalid')
    # All logical validation precedes live mutations. Hardware allocation or
    # device failures during copies are not promised transactional rollback.
    _apply(agent, saved['agent_state'], True)
    replay.load_state_dict(saved['replay_state'])
    env.load_state_dict(saved['env_state'])
    obs = saved['obs'].to(device=device, dtype=torch.float32).contiguous()
    random.setstate(rng['python']); np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch_cpu'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state(rng['torch_cuda'].cpu(), device=device)
    for attr, key in (
        ('_training_fig10_restored_state', 'training_fig10_state'),
        ('_training_top20_restored_state', 'training_top20_state'),
        ('_training_diagnostics_restored_v421', 'training_diagnostics_state_v421'),
        ('_training_window_restored_v421', 'training_window_state_v421')):
        setattr(env, attr, saved.get(key))
    out = (obs, saved['step'], total_updates, saved.get('last_eval'), best_eval_return)
    del saved
    if device.type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return out
