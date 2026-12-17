"""Identity of a batch-dependent Warp world bank, validated before reuse."""
import hashlib
import json


def expected_chunks(base_seed,episodes,batch_envs):
    if any(type(x) is not int or x<1 for x in (base_seed,episodes,batch_envs)):
        raise ValueError('Invalid evaluation seed-bank dimensions')
    result=[]
    for start in range(0,episodes,batch_envs):
        seed=base_seed+10_000*(start//batch_envs)
        if seed>2**31-1:raise ValueError('Evaluation seed-bank exceeds int32')
        result.append(dict(seed=seed,worlds=min(batch_envs,episodes-start)))
    return result


def seed_bank_id(base_seed,episodes,batch_envs,*,protocol=None):
    if protocol is not None:
        from scripts.eval_pool8100.seed_metadata_v421 import independent_bank_id,PROTOCOL
        if protocol!=PROTOCOL:raise ValueError('Unknown evaluation seed protocol')
        return independent_bank_id(base_seed,episodes)
    payload=dict(schema='V420_BATCHED_WORLD_BANK_1',base_seed=base_seed,
                 episodes=episodes,batch_envs=batch_envs,
                 chunks=expected_chunks(base_seed,episodes,batch_envs))
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def validate_seed_bank(row,base_seed,episodes,*,batch_envs=None):
    if row.get('seed_protocol') is not None:
        from scripts.eval_pool8100.seed_metadata_v421 import validate_independent_record
        return validate_independent_record(row,base_seed,episodes)
    chunks=row.get('chunks');recorded=row.get('eval_batch_envs')
    if recorded is None and chunks:recorded=chunks[0].get('worlds')
    if recorded is None:
        if batch_envs is not None:raise ValueError('Cannot prove legacy evaluation seed-bank batch identity')
        return  # Read-only legacy plotting; never accepted for production reuse.
    if batch_envs is not None and recorded!=batch_envs:
        raise ValueError('Evaluation seed-bank batch_envs mismatch')
    observed=[{k:c.get(k) for k in ('seed','worlds')} for c in chunks] if chunks is not None else None
    if observed!=expected_chunks(base_seed,episodes,recorded):
        raise ValueError('Evaluation seed-bank chunks mismatch')
    identity=seed_bank_id(base_seed,episodes,recorded)
    if row.get('seed_bank_id',identity)!=identity:
        raise ValueError('Evaluation seed-bank digest mismatch')
