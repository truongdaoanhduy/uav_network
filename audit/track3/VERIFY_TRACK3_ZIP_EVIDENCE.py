#!/usr/bin/env python3
"""Independent verification of V394 Track3 full-source ZIP (CRC, hashes, 111+21, notebook)."""
from __future__ import annotations
import ast,hashlib,json,sys,zipfile
from pathlib import Path


def verify(path:Path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None,'ZIP CRC error'
        names=set(z.namelist())
        assert len(names)==len(z.namelist()),'duplicate ZIP entries'
        manifest=z.read('SOURCE_SHA256_MANIFEST.txt').decode().splitlines()
        assert len(manifest)==len(names)-1
        seen=set()
        for line in manifest:
            sha,name=line.split('  ',1)
            assert name in names and name not in seen,name
            assert hashlib.sha256(z.read(name)).hexdigest()==sha,name
            seen.add(name)
        assert seen==names-{'SOURCE_SHA256_MANIFEST.txt'}
        meta=json.loads(z.read('RELEASE_METADATA.json'))
        assert meta['cpu_selected_regression']=='458 passed, 144 subtests passed'
        assert meta['cuda_parity_verified'] is False
        assert meta['real_gpu_profiling_done'] is False
        assert meta['production_routing']=='neighbor82 (no production DSDV)'
        source=z.read('V394_TRACK3_KAGGLE_FP32_START_HERE.md').decode()
        assert 'Track3' in source and 'Neighbor82' in source
        statuses=json.loads(z.read('audit/track1/TRACK1_21_STATUS_AFTER_CPU.json'))
        master=json.loads(z.read('audit/master_domains_1_to_5/MASTER_111_ISSUES_FULL.json'))
        assert len(statuses)==21 and len(master)==111
        for row in statuses:
            for filename in row['source_paths']+row['evidence']+[row['original_audit_record']]:
                assert filename in names,(row['id'],filename)
        ref='audit/track3/reference_input/V394_GPU_2xT4_FP32_MATD3_MASAC_AND_REMAINING21_FIXES_20261211.zip'
        assert hashlib.sha256(z.read(ref)).hexdigest()=='c835de998fe5e92a0244c48ffc1d4e5aee2311bc2bac625a6ce95ceb307672a9'
        budget=json.loads(z.read('audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json'))
        assert budget['replay']['total_bytes']==2348228628
        assert budget['radio_soa_bytes']==1544947712
        assert budget['allocatable_transitions']==1000448
        assert not budget['has_cuda_measurement']
        assert '458 passed, 144 subtests passed' in z.read('audit/track3/FINAL_TRACK1_PLUS_TRACK3_SELECTED_CPU_REGRESSION.log').decode()
        notebook=json.loads(z.read('notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb'))
        assert len(notebook['cells'])==13
        for cell in notebook['cells']:
            if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
        paths=z.read('SOURCE_GIT_TRACKED_PATHS.txt').decode().splitlines()
        assert len(paths)==meta['git_tracked_regular_files_included']
        assert all(p in names for p in paths)
        upstream=[p for p in names if p.startswith('third_party/UavNetSim/')]
        assert len(upstream)==136,len(upstream)
        # Original independent D1-D5 evidence file hashes stay unmodified.
        ev=json.loads(z.read('audit/master_domains_1_to_5/EVIDENCE_VERIFICATION_111.json'))
        assert len(ev['unique_evidence_files'])==106
        for p,v in ev['unique_evidence_files'].items():
            assert hashlib.sha256(z.read(p)).hexdigest()==v['sha256'],p
    print('TRACK3_ZIP_PASS',path.name,'entries',len(names),'gittracked',len(paths),
          'original_issues',len(master),'track1_remaining',len(statuses),
          'historic_evidence',106,'UavNetSim',len(upstream),'notebook_cells',13)

if __name__=='__main__':
    verify(Path(sys.argv[1]))
