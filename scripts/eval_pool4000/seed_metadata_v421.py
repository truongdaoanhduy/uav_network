"""Persistent episode seed identities, independent of worker batch placement."""
import hashlib
import json
import re

PROTOCOL='V421_INDEPENDENT_EPISODE_SEEDS_1'


def case_seeds(base_seed, episodes):
    if (type(base_seed) is not int or type(episodes) is not int or episodes<1
            or base_seed<0 or base_seed+episodes-1>2**31-1):
        raise ValueError('Invalid independent case seed range')
    return list(range(base_seed,base_seed+episodes))


def independent_bank_id(base_seed,episodes):
    payload=dict(protocol=PROTOCOL,case_seeds=case_seeds(base_seed,episodes),logical_world_index=0)
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def independent_metadata(base_seed,episodes,map_hashes):
    seeds=case_seeds(base_seed,episodes)
    if (len(map_hashes)!=episodes or len(set(map_hashes))!=episodes
            or any(not isinstance(h,str) or re.fullmatch('[0-9a-f]{64}',h) is None for h in map_hashes)):
        raise ValueError('Missing or duplicate independent map hashes')
    return dict(seed_protocol=PROTOCOL,case_seeds=seeds,case_map_sha256=list(map_hashes),
                seed_bank_id=independent_bank_id(base_seed,episodes))


def validate_independent_record(row,base_seed,episodes,*,expected_map_hashes=None):
    maps=row.get('case_map_sha256')
    if not isinstance(maps,list):raise ValueError('Independent evaluation missing case_map_sha256 list')
    wanted=independent_metadata(base_seed,episodes,maps)
    for key,value in wanted.items():
        if row.get(key)!=value:raise ValueError('Independent evaluation seed-bank mismatch: '+key)
    if expected_map_hashes is not None and maps!=expected_map_hashes:
        raise ValueError('Independent evaluation case_map_sha256 cohort drift')
    rows=row.get('metrics',{}).get('episode_records')
    if not isinstance(rows,list) or len(rows)!=episodes:raise ValueError('Incomplete independent seed-bank episodes')
    for i,(record,seed,digest) in enumerate(zip(rows,wanted['case_seeds'],maps)):
        if (record.get('eval_case_id')!=i or record.get('eval_seed')!=seed
                or record.get('map_sha256')!=digest):
            raise ValueError('Independent episode seed/map identity mismatch')
