"""Scalar analysis columns must not prevent publishing the lossless journal.

JSON permits a field to change scalar type or exceed Arrow's integer range.
Such a column uses JSON strings and explicit field metadata in that shard.
The raw JSON column remains the canonical lossless representation. Consumers
combining shards still need to reconcile schema changes across shards.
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
