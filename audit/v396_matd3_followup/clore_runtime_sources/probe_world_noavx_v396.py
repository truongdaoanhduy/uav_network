import runpy,sys
from experimental_cpu_target_guard import install_cpu_target_guard
install_cpu_target_guard()
sys.argv=['probe_world_startup_v396.py','--device','cpu','--cpu-generic','--cache-dir','/workspace/v396-cpu-noavx-attribute-cache']
runpy.run_path('probe_world_startup_v396.py',run_name='__main__')
