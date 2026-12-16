import hashlib
import json
import zipfile
import pytest
from scripts.gpu.v190_hf_episode_rebuild import restore
from scripts.gpu.v191_hf_raw_restore import restore_stream


@pytest.mark.parametrize('generic',[False,True])
def test_checksum_and_decompression_consume_same_single_fetch(tmp_path,generic):
    raw=b'{"step":1}\n';archive=tmp_path/'source.zip'
    meta=dict(stream='episodes',start_byte=0,end_byte=len(raw),rows=1,
              raw_sha256=hashlib.sha256(raw).hexdigest())
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('episodes.jsonl',raw);z.writestr('SHA256_MANIFEST.json',json.dumps(meta))
    prefix=hashlib.sha256(archive.read_bytes()).hexdigest()[:12]
    name=f'episodes_{0:012d}_{len(raw):012d}_{prefix}.zip';calls=[]
    def fetch(path):
        calls.append(path)
        if len(calls)>1:raise AssertionError('Repeated remote fetch after checksum')
        return archive
    target=tmp_path/'restored.jsonl'
    if generic:restore_stream('episodes',[name],fetch,target)
    else:restore([name],fetch,target)
    assert target.read_bytes()==raw and calls==[name]
