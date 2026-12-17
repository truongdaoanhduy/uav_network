"""Independent case identity is separate from the execution batch layout."""
import copy
from types import SimpleNamespace

import pytest

from scripts.eval_pool8100.seeded_worlds_v421 import PROTOCOL,case_seeds


def test_validation_and_test_are_distinct_unique_seed_banks():
    validation=case_seeds(1000000044,100)
    test=case_seeds(2000000044,1000)
    assert len(set(validation))==100 and len(set(test))==1000
    assert not set(validation)&set(test)
    assert 44 not in validation+test


def test_independent_bank_digest_and_validation_do_not_depend_on_batch_size():
    from baselines_clean.evaluation_seed_bank_v420 import seed_bank_id,validate_seed_bank
    from scripts.eval_pool8100.seed_metadata_v421 import independent_metadata
    from tests.test_v420_deferred_seed_contract import row
    record=row();records=record['metrics']['episode_records']
    identity=dict(case_seeds=case_seeds(1000000044,2),case_map_sha256=['a'*64,'b'*64])
    for i,r in enumerate(records):r.update(eval_seed=identity['case_seeds'][i],map_sha256=identity['case_map_sha256'][i])
    record.update(independent_metadata(1000000044,2,identity['case_map_sha256']))
    assert seed_bank_id(1000000044,2,1,protocol=PROTOCOL)==seed_bank_id(1000000044,2,2,protocol=PROTOCOL)
    validate_seed_bank(record,1000000044,2,batch_envs=1)
    corrupt=copy.deepcopy(record);corrupt['metrics']['episode_records'][1]['eval_seed']+=1
    with pytest.raises(ValueError,match='seed'):validate_seed_bank(corrupt,1000000044,2,batch_envs=1)


@pytest.mark.parametrize('backend',['sequential','pool8100'])
def test_independent_test_runs_1000_worlds_in_one_batch(backend):
    from scripts.eval_pool8100.coordinator import test_batch_envs
    args=SimpleNamespace(seed_protocol=PROTOCOL,eval_backend=backend,device='cuda:0',
                         test_episodes=1000,eval_batch_envs=100)
    assert test_batch_envs(args)==1000
