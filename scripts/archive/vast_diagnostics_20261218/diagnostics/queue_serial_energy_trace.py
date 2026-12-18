from pathlib import Path
import time,os,sys,json
status=Path('/tmp/shell_mcp/jobs/b9d96ef329d5.exit.json')
print('Waiting for owned Val100 job to release CUDA context',flush=True)
while not status.exists():time.sleep(1)
print('Val100 exited',status.read_text(),flush=True)
time.sleep(2)
os.execv(sys.executable,[sys.executable,'/root/V421_ROOTCAUSE_EVIDENCE_20261217/ee59_energy_trace_serial.py'])
