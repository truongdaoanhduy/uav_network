from pathlib import Path
p=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/minimal_cpu_reset_info_all.py')
s=p.read_text().replace("wp.config.cpu_compiler_flags=''","wp.config.cpu_compiler_flags='-target-cpu x86-64 -target-feature -avx -target-feature -avx2 -target-feature -fma'")
exec(compile(s,str(p),'exec'))
