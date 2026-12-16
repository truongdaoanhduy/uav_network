import json
import pytest
from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
from scripts.v419_deferred_val100_test1000 import _read_completed_validation,VAL_SEED


def row():
    cases=[]
    for i in range(2):
        cases.append(dict(eval_case_id=i,world_id=i,episode_return=0.,episode_length=1,
            gcs_true_targets=0.,gcs_false_positive_cells=0.,gcs_uncertainty_sum=400.,
            safety_uav_step_events=0.,gcs_data_offered=1,gcs_data_received=0,
            gcs_data_unique_arrivals=0,gcs_data_delay_sum_us=0,gcs_pending_cohorts=0,
            gcs_cohort_valid=True,gcs_cohort_matured=True))
    return dict(vector_step=0,actor_sha256='a'*64,eval_seed_base=VAL_SEED,
        requested_episodes=2,eval_batch_envs=2,paired_seed_bank=True,deterministic=True,
        chunks=[dict(seed=VAL_SEED,worlds=2)],metrics=summarize_episode_rows(cases))


def test_validation_resume_refuses_a_changed_batch_dependent_world_seed_bank(tmp_path):
    path=tmp_path/'validation.jsonl';r=row();path.write_text(json.dumps(r)+'\n')
    bank={'snapshots':[{'vector_step':0,'sha256':'a'*64}]}
    with pytest.raises(ValueError,match='seed.bank|batch'):
        _read_completed_validation(path,bank,2,batch_envs=1)


def test_corrupt_actual_chunk_seeds_cannot_hide_behind_valid_base_seed(tmp_path):
    path=tmp_path/'validation.jsonl';r=row();r['chunks'][0]['seed']+=1
    path.write_text(json.dumps(r)+'\n')
    bank={'snapshots':[{'vector_step':0,'sha256':'a'*64}]}
    with pytest.raises(ValueError,match='seed.bank|batch'):
        _read_completed_validation(path,bank,2)
