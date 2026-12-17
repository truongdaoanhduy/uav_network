"""Resume recomputes unreadable cache bytes while retaining validation errors."""
import json
from pathlib import Path
import pytest

def harness(tmp_path,monkeypatch):
    import torch
    from scripts.eval_pool4000 import coordinator as c
    from scripts import v419_deferred_val100_test1000 as w
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(w,'_source_check',lambda bank:None)
    monkeypatch.setattr(c,'evaluation_source_digest',lambda:'f'*64)
    launches=[]
    def worker(commands,**kwargs):
        launches.extend(commands)
        for argv,_ in commands:
            Path(argv[argv.index('--output')+1]).write_text('{"valid": true}')
    def verify(value,request):
        if value!={'valid':True}:raise ValueError('worker identity mismatch')
        return [dict(actor_sha256='a'*64)]
    monkeypatch.setattr(c,'run_concurrent',worker)
    monkeypatch.setattr(c,'verify_worker',verify)
    def evaluate():
        return c.evaluate_validation_pool(bank={},jobs=[dict(snapshot=dict(vector_step=0,sha256='a'*64),origin='base')],output_dir=tmp_path,gpu_spec='0')
    assert evaluate()=={'a'*64:dict(actor_sha256='a'*64)}
    path=next((tmp_path/'pool4000').glob('*.result.json'))
    return evaluate,path,launches

@pytest.mark.parametrize('broken',[b'{"valid":',b'\xff\xfe',b''])
def test_resume_quarantines_unreadable_cache_and_recomputes(tmp_path,monkeypatch,broken):
    evaluate,path,launches=harness(tmp_path,monkeypatch)
    path.write_bytes(broken)
    with pytest.warns(RuntimeWarning,match='quarantin'):
        assert 'a'*64 in evaluate()
    assert len(launches)==2
    quarantined=list(path.parent.glob(path.name+'.corrupt-*'))
    assert len(quarantined)==1 and quarantined[0].read_bytes()==broken
    assert json.loads(path.read_text())=={'valid':True}
    evaluate()
    assert len(launches)==2

def test_valid_json_with_wrong_identity_fails_without_relaunch(tmp_path,monkeypatch):
    evaluate,path,launches=harness(tmp_path,monkeypatch)
    path.write_text('{"valid": false}')
    with pytest.raises(ValueError,match='identity'):evaluate()
    assert len(launches)==1
    assert not list(path.parent.glob(path.name+'.corrupt-*'))

def test_bad_fresh_worker_output_is_not_retried_in_a_loop(tmp_path,monkeypatch):
    evaluate,path,launches=harness(tmp_path,monkeypatch)
    path.unlink()
    from scripts.eval_pool4000 import coordinator as c
    def bad(commands,**kwargs):
        launches.extend(commands)
        for argv,_ in commands:Path(argv[argv.index('--output')+1]).write_text('{')
    monkeypatch.setattr(c,'run_concurrent',bad)
    with pytest.raises(json.JSONDecodeError):evaluate()
    assert len(launches)==2
