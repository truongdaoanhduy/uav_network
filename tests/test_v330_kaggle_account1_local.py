import json
from scripts.check_kaggle_account1 import validate_account1_file
import pytest


def test_only_account1_accepted_and_other_key_sections_preserved(tmp_path):
    path=tmp_path/"key.txt"
    obj={"kaggle":{"accounts":[{"name":"account_1","token":"X"*37,"enabled":True}],
                    "selection":{"strategy":"max_remaining_gpu_hours"}},
         "wandb":{"mode":"offline"},"huggingface":{"dataset":"unchanged"}}
    path.write_text(json.dumps(obj))
    assert validate_account1_file(path)=={"active_accounts":["account_1"],
                                           "other_sections_preserved":["huggingface","wandb"]}
    obj["kaggle"]["accounts"].append({"name":"account_2","token":"Y"*37,"enabled":True})
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="Exactly one"):
        validate_account1_file(path)


def test_local_credential_file_is_single_account_no_token_output():
    from pathlib import Path
    path=Path("/home/aduy/Documents/NCKH/uav_network/key.txt")
    if not path.exists(): pytest.skip("No local key on this machine")
    obj=json.loads(path.read_text())
    assert len(obj["kaggle"]["accounts"])==1
    assert validate_account1_file(path)["active_accounts"]==["account_1"]
