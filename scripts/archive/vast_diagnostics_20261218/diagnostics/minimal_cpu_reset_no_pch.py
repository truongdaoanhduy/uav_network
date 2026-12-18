from pathlib import Path
p=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/minimal_cpu_reset_info_all.py')
s=p.read_text().replace("wp.config.cpu_compiler_flags=''","wp.config.cpu_compiler_flags=''\nwp.config.use_precompiled_headers=False")
exec(compile(s,str(p),'exec'))
