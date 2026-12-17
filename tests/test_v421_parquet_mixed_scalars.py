"""Valid JSON scalar variation must not stop lossless log archival."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from baselines_clean.compressed_journal_v420 import archive_dir, compact_journal
from baselines_clean.journal_v420 import append_records, read_jsonl_lines


@pytest.mark.parametrize('values', [[1, 'unavailable'], [True, 1], [2**80, 1]])
def test_mixed_or_large_scalar_column_does_not_block_archiving(tmp_path, values):
    path = tmp_path / 'training_diagnostics.jsonl'
    records = [dict(step=i, optional=value, loss=1.25+i)
               for i, value in enumerate(values)]
    append_records(path, records)
    raw = path.read_bytes().splitlines()
    compact_journal(path, force=True)
    entry = json.loads((archive_dir(path) / 'index.json').read_text())['shards'][0]
    assert entry['compression'] == 'zstd'
    table = pq.read_table(archive_dir(path) / entry['parquet_file'])
    assert [x.encode() for x in table['__raw_json_v421'].to_pylist()] == raw
    assert [json.loads(x) for x in table['optional'].to_pylist()] == values
    assert table.schema.field('optional').metadata[b'v421_encoding'] == b'json_scalar'
    assert pa.types.is_floating(table.schema.field('loss').type)
    assert [json.loads(x) for x in read_jsonl_lines(path)] == records


def test_normal_scalar_columns_keep_their_numeric_types(tmp_path):
    path = tmp_path / 'training_diagnostics.jsonl'
    append_records(path, [dict(step=1, loss=1.5), dict(step=2, loss=2.5)])
    compact_journal(path, force=True)
    entry = json.loads((archive_dir(path) / 'index.json').read_text())['shards'][0]
    schema = pq.read_schema(archive_dir(path) / entry['parquet_file'])
    assert pa.types.is_int64(schema.field('step').type)
    assert pa.types.is_float64(schema.field('loss').type)
