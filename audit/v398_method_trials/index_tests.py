"""Index separate pytest executions without adding repeated tests together."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    records=[]
    for p in sorted((HERE/'evidence').glob('*.xml')):
        root=ET.parse(p).getroot();cases=root.findall('.//testcase')
        fail=sum(len(c.findall('failure')) for c in cases)
        error=sum(len(c.findall('error')) for c in cases)
        skip=sum(bool(c.findall('skipped')) for c in cases)
        passed=sum(not any(c.findall(tag) for tag in ('failure','error','skipped')) for c in cases)
        item={'execution':p.stem,'testcase_elements':len(cases),'passed':passed,
              'failure_elements':fail,'error_elements':error,'skipped':skip,
              'xml':str(p.relative_to(ROOT)),'xml_sha256':sha(p),
              'log':str(p.with_suffix('.log').relative_to(ROOT)),
              'log_sha256':sha(p.with_suffix('.log')),
              'device':'cuda:0' if p.stem.startswith('CUDA_') else 'cpu'}
        receipt=p.with_name(p.stem+'_RECEIPT.json')
        if receipt.exists():
            r=json.loads(receipt.read_text())
            assert r['xml_sha256']==item['xml_sha256'] and r['log_sha256']==item['log_sha256'],p
            item['exit_code']=r['exit_code'];item['source_sha256']=r['test_source_sha256']
        if p.stem=='RED_MISSING_HARNESS':
            item['interpretation']='Expected initial import/collection failure before audit module existed; not a production bug.'
        elif p.stem=='METHOD_CONTRACTS_V1_CPU':
            item['interpretation']='One overstrict test expected grad=None; torch.cat may allocate exactly zero gradients. Replaced with zero-influence assertion.'
        elif p.stem in ('REVIEW_PROBE_RED_CPU','REVIEW_PROBE_GREEN_CPU'):
            item['interpretation']='Initial probe regression setup lacked the historical fixture on Sandbox. Retain actual failures; GREEN in a filename is not a pass claim.'
        elif p.stem=='REVIEW_PROBE_RED_V2_CPU':
            item['interpretation']='Patched launcher remained active after two writes were rejected. Historical fixture missing; receipt wrapper also failed. Not a valid RED against old launcher.'
        elif p.stem=='REVIEW_PROBE_ISOLATED_RED_CPU':
            item['interpretation']='Old launcher tested only in a new isolated temporary copy: two incompatible probes reached Popen. Mocked child output, no CUDA World execution.'
        elif p.stem=='REVIEW_PROBE_GREEN_V2_CPU':
            item['interpretation']='Final patched launcher: three CPU contract tests pass. Child output is a unit fixture, not CUDA World evidence.'
        records.append(item)
    out={'schema':'V398_PYTEST_EXECUTIONS','executions':records,
         'do_not_sum_overlapping_executions':True,
         'current_gate_names':['CPU_CONTRACTS_V3','CUDA_CONTRACTS_V1','REVIEW_PROBE_GREEN_V2_CPU']}
    (HERE/'TEST_EXECUTIONS_V398.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps([{k:r[k] for k in ('execution','passed','failure_elements','error_elements','skipped','device')} for r in records]))


if __name__=='__main__':
    main()
