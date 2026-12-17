"""Read real shards with conflicting Arrow schemas through canonical raw JSON."""
import json
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from baselines_clean.compressed_journal_v420 import archive_dir,compact_journal
from baselines_clean.journal_v420 import append_records


def shards(tmp_path):
    journal=tmp_path/'training_diagnostics.jsonl'
    records=[{'step':1,'value':1,'nested':{'a':[1,2]},'nested.a':'literal'},
             {'step':2,'value':'unavailable','nested':{'a':None}},
             {'step':3,'value':2**80,'flags':[True,False]}]
    paths=[]
    for record in records:
        append_records(journal,[record]);compact_journal(journal,force=True)
        index=json.loads((archive_dir(journal)/'index.json').read_text())
        paths.append(archive_dir(journal)/index['shards'][-1]['parquet_file'])
    return records,paths


def test_heterogeneous_shards_preserve_json_types_nested_values_and_order(tmp_path):
    from baselines_clean.parquet_view_v421 import iter_parquet_json_records
    records,paths=shards(tmp_path)
    with pytest.raises((pa.ArrowInvalid,pa.ArrowTypeError,pa.ArrowNotImplementedError)):
        pq.read_table(paths)
    assert list(iter_parquet_json_records(paths,batch_size=1))==records


def test_single_path_accepts_typed_json_fallback_without_coercing_big_integer(tmp_path):
    from baselines_clean.parquet_view_v421 import iter_parquet_json_records
    records,paths=shards(tmp_path)
    assert list(iter_parquet_json_records(paths[-1]))==records[-1:]
    assert isinstance(list(iter_parquet_json_records(paths[-1]))[0]['value'],int)


@pytest.mark.parametrize('raw',[None,'not JSON','[1,2]'])
def test_missing_invalid_or_nonobject_canonical_records_fail_explicitly(tmp_path,raw):
    from baselines_clean.parquet_view_v421 import iter_parquet_json_records
    path=tmp_path/'bad.parquet'
    pq.write_table(pa.table({'unrelated':[1]}) if raw is None else
                   pa.table({'__raw_json_v421':[raw]}),path)
    with pytest.raises(ValueError,match='canonical JSON'):
        list(iter_parquet_json_records(path))


@pytest.mark.parametrize('size',[0,-1,True,1.5])
def test_batch_size_is_a_positive_integer(tmp_path,size):
    from baselines_clean.parquet_view_v421 import iter_parquet_json_records
    with pytest.raises(ValueError,match='batch_size'):
        list(iter_parquet_json_records([],batch_size=size))
