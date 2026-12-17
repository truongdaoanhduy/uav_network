"""Scalar analysis columns must not prevent publishing the lossless journal.

JSON permits a field to change scalar type or exceed Arrow's integer range.
Such a column uses JSON strings and explicit field metadata in that shard.
The raw JSON column remains the canonical lossless representation. Consumers
combining shards should read the canonical JSON column with the streaming reader
below, rather than ask Arrow to coerce unrelated scalar analysis columns.
"""
import json


def scalar_analysis_table(rows, pa):
    arrays = []
    fields = []
    for key in sorted({key for row in rows for key in row}):
        values = [row.get(key) for row in rows]
        metadata = None
        try:
            array = pa.array(values)
        except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
            array = pa.array([json.dumps(value, allow_nan=False, separators=(',', ':'))
                              for value in values], type=pa.string())
            metadata = {b'v421_encoding': b'json_scalar'}
        arrays.append(array)
        fields.append(pa.field(key, array.type, metadata=metadata))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))



def iter_parquet_json_records(paths, *, batch_size=4096):
    """Yield original JSON objects across evolving shard schemas, in input order.

    Analysis only: this does not replace archive manifest/checksum verification.
    Read one fixed column per batch; do not merge scalar schemas or infer types
    from JSON-looking strings. Missing canonical data is an explicit error.
    """
    from pathlib import Path
    import pyarrow.parquet as pq
    if type(batch_size) is not int or batch_size<1:
        raise ValueError('batch_size must be a positive integer')
    if isinstance(paths,(str,Path)):paths=[paths]
    column='__raw_json_v421'
    for path in paths:
        with Path(path).open('rb') as stream:
            parquet=pq.ParquetFile(stream)
            if column not in parquet.schema_arrow.names:
                raise ValueError('Parquet shard lacks canonical JSON records')
            for batch in parquet.iter_batches(batch_size=batch_size,columns=[column]):
                for raw in batch.column(0).to_pylist():
                    try:record=json.loads(raw)
                    except (TypeError,json.JSONDecodeError) as exc:
                        raise ValueError('Invalid canonical JSON record in Parquet shard') from exc
                    if not isinstance(record,dict):
                        raise ValueError('Parquet canonical JSON record must be an object')
                    yield record
