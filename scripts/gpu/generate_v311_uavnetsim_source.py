#!/usr/bin/env python3
"""Reproducible upstream -> Warp compile-time constant generation, NO hand-copied PHY/MAC numbers.

Only the pinned UavNetSim source defines *borrowed* values. The emitted pure
Python module is an immutable/generated snapshot so Warp can JIT-compile kernels
without importing SimPy, Sionna or the UavNetSim Python environment in CUDA.
Usage: python scripts/gpu/generate_v311_uavnetsim_source.py [--check]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import pprint
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
# Direct script execution starts sys.path at scripts/gpu, not the repo root.
# The documented CLI must work without an inherited PYTHONPATH.
if __package__ in (None, ''):
 sys.path.insert(0, str(ROOT))
UPSTREAM=ROOT/'third_party/UavNetSim'
OUTPUT=ROOT/'research/zhang_xue/src/zhang_xue/communication/uavnetsim_borrowed_v311.py'
WATCHED=(
 'utils/config.py','utils/ieee_802_11.py','phy/a2a.py','phy/channel.py',
 'mac/csma_ca.py','routing/parameters.py','routing/greedy/greedy.py',
 'routing/dsdv/dsdv.py','routing/dsdv/dsdv_routing_table.py',
 'entities/drone.py',
 # V323: all source modules that define the active packet PHY/MAC/DSDV
 # and the original optional Airspace/terrain/GCS-related dependencies.
 'allocation/channel_assignment.py','scene/airspace.py','scene/terrain.py',
 'phy/sionna_rt.py','phy/phy.py','entities/packet.py',
 'routing/dsdv/dsdv_packet.py','simulator/metrics.py',
)


def _checked(args, cwd: Path) -> bytes:
 p=subprocess.run(args,cwd=cwd,check=False,capture_output=True)
 if p.returncode:
  raise RuntimeError(f"Source extraction failed: {args!r}\n{p.stderr.decode('utf-8','replace')[-1200:]}")
 return p.stdout


def _jitter_from_ast() -> tuple[int,int]:
 tree=ast.parse((UPSTREAM/'routing/dsdv/dsdv.py').read_text())
 for node in ast.walk(tree):
  if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='randint':
   if len(node.args)==2 and all(isinstance(a,ast.Constant) and type(a.value) is int for a in node.args):
    if isinstance(node.func.value,ast.Attribute) and node.func.value.attr=='rng_routing':
     return int(node.args[0].value),int(node.args[1].value)
 raise RuntimeError('UavNetSim periodic Greedy HELLO jitter expression not found')


def _feed_packet_poll_from_ast() -> int:
 tree=ast.parse((UPSTREAM/'entities/drone.py').read_text(encoding='utf-8-sig'))
 for cls in tree.body:
  if not isinstance(cls,ast.ClassDef) or cls.name!='Drone':
   continue
  for fn in cls.body:
   if isinstance(fn, (ast.FunctionDef,ast.AsyncFunctionDef)) and fn.name=='feed_packet':
    for node in ast.walk(fn):
     if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='timeout':
      if (len(node.args)==1 and isinstance(node.args[0],ast.Constant)
          and type(node.args[0].value) is int):
       return int(node.args[0].value)
 raise RuntimeError('UavNetSim Drone.feed_packet yield env.timeout(constant) not found')


def _dsdv_waiting_poll_from_ast() -> int:
 # Derive Dsdv.__init__ self.check_interval directly from pinned source,
 # not a second YAML constant. Reject any unexpected expression change.
 tree=ast.parse((UPSTREAM/'routing/dsdv/dsdv.py').read_text())
 for cls in tree.body:
  if isinstance(cls,ast.ClassDef) and cls.name=='Dsdv':
   for fn in cls.body:
    if isinstance(fn,ast.FunctionDef) and fn.name=='__init__':
     for node in ast.walk(fn):
      if not isinstance(node,ast.Assign):continue
      if len(node.targets)!=1 or not isinstance(node.targets[0],ast.Attribute):continue
      if node.targets[0].attr!='check_interval':continue
      rhs=node.value
      if isinstance(rhs,ast.BinOp) and isinstance(rhs.op,ast.Mult) and all(
          isinstance(v,ast.Constant) and isinstance(v.value,(int,float))
          for v in (rhs.left,rhs.right)):
       return int(round(rhs.left.value*rhs.right.value))
 raise RuntimeError('UavNetSim DSDV check_interval source AST expression changed')


def _source_channel_contract_from_ast() -> tuple[tuple[int,int,int],int,int]:
    """Read the ACTUAL UavNetSim channel choice/overlap expressions from source.

    Source change fails closed, unlike a separately copied 1/6/11 constant.
    """
    tree=ast.parse((UPSTREAM/'allocation/channel_assignment.py').read_text())
    cls=next(v for v in tree.body if isinstance(v,ast.ClassDef) and v.name=='ChannelAssigner')
    fns={x.name:x for x in cls.body if isinstance(x,ast.FunctionDef)}
    arr=[v.value for v in ast.walk(fns['_random_ondemand_assignment'])
         if isinstance(v,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='available_channels' for t in v.targets)]
    if len(arr)!=1 or not isinstance(arr[0],ast.List):
        raise RuntimeError('ChannelAssigner.available_channels source AST changed')
    chans=tuple(ast.literal_eval(arr[0]))
    compares=[v for v in ast.walk(fns['adjacent_channel_interference_check'])
              if isinstance(v,ast.Compare) and len(v.ops)==1 and isinstance(v.ops[0],ast.Lt)]
    bounds=[int(v.comparators[0].value) for v in compares if
            isinstance(v.comparators[0],ast.Constant) and isinstance(v.comparators[0].value,int)]
    # Original __init__ seeded random.Random(node_id+sim_seed+66).
    const=[int(v.value) for v in ast.walk(fns['__init__']) if isinstance(v,ast.Constant)
           and type(v.value)==int and v.value==66]
    if chans != (1,6,11) or bounds != [5] or len(const)!=1:
        raise RuntimeError(f'Unsupported source channel AST: {chans!r}, {bounds!r}, {const!r}')
    return chans,bounds[0],const[0]


def build_snapshot() -> tuple[dict,dict]:
 # Use the same source pin contract as V309, not a separate manual commit ID.
 from scripts.gpu.v309_uavnetsim_borrowed_contract import UPSTREAM_COMMIT
 if not UPSTREAM.is_dir():
  raise RuntimeError('Missing third_party/UavNetSim original source checkout')
 head=_checked(['git','rev-parse','HEAD'],UPSTREAM).decode().strip()
 if head!=UPSTREAM_COMMIT:
  raise RuntimeError(f'UavNetSim source pin changed: {head} != {UPSTREAM_COMMIT}')
 hashes={}
 for f in WATCHED:
  raw=(UPSTREAM/f).read_bytes()
  if raw != _checked(['git','show',f'{head}:{f}'],UPSTREAM):
   raise RuntimeError('Pinned upstream file locally modified: '+f)
  hashes[f]=hashlib.sha256(raw).hexdigest()
 # Import the upstream config and models without importing them in learner space.
 # Direct original UavNetSim modules, not a rewritten Python approximation.
 program="""import json, math
from utils import config as c
from phy import a2a
from routing.parameters import ROUTING_PARAMETER_DEFINITIONS as rp
radio=dict(
 source_pin=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),
 frequency_hz=c.CARRIER_FREQUENCY,
 bit_rate=c.BIT_RATE,
 bandwidth_hz=c.BANDWIDTH,
 tx_power_w=c.TRANSMITTING_POWER,
 noise_density_dbm_hz=c.THERMAL_NOISE_DENSITY_DBM_HZ,
 noise_figure_db=c.RECEIVER_NOISE_FIGURE_DB,
 noise_w=c.noise_power_watt(),
 cca_dbm=c.CCA_THRESHOLD_DBM,
 cca_w=10**((c.CCA_THRESHOLD_DBM-30)/10),
 sinr_db=c.SINR_THRESHOLD_DB,
 sinr_linear=10**(c.SINR_THRESHOLD_DB/10),
 cw_min=c.CW_MIN,
 difs_us=c.DIFS_DURATION,
 sifs_us=c.SIFS_DURATION,
 slot_us=c.SLOT_DURATION,
 ack_timeout_us=round(c.ACK_TIMEOUT),
 ack_bytes=c.ACK_PACKET_LENGTH//8,
 ack_airtime_us=round(c.ACK_PACKET_LENGTH/c.BIT_RATE*1e6),
 max_retx=c.MAX_RETRANSMISSION_ATTEMPT,
 queue_cap=c.MAX_QUEUE_SIZE,
 packet_lifetime_us=round(c.PACKET_LIFETIME),
 ip_header_bytes=c.IP_HEADER_LENGTH//8,
 mac_header_bytes=c.MAC_HEADER_LENGTH//8,
 phy_header_bytes=c.PHY_HEADER_LENGTH//8,
 lower_header_bytes=(c.IP_HEADER_LENGTH+c.MAC_HEADER_LENGTH+c.PHY_HEADER_LENGTH)//8,
 lower_header_us=round((c.IP_HEADER_LENGTH+c.MAC_HEADER_LENGTH+c.PHY_HEADER_LENGTH)/c.BIT_RATE*1e6),
 hello_packet_bytes=c.HELLO_PACKET_LENGTH//8,
 hello_airtime_us=round(c.HELLO_PACKET_LENGTH/c.BIT_RATE*1e6),
 hello_interval_us=round(rp['DSDV']['hello_interval_s']['default']*1e6),
 dsdv_purge_interval_us=round(rp['DSDV']['purge_interval_s']['default']*1e6),
 neighbor_lifetime_us=round(rp['DSDV']['table_entry_lifetime_s']['default']*1e6),
 light_speed_m_s=a2a.SPEED_OF_LIGHT_M_S,
 a2a_los_model=c.LOS_A2A_MODEL,
 a2a_nlos_model=c.NLOS_A2A_MODEL,
 a2a_los_exponent=a2a.LOS_MODELS[c.LOS_A2A_MODEL]['path_loss_exponent'],
 a2a_los_extra_loss_db=a2a.LOS_MODELS[c.LOS_A2A_MODEL]['excess_loss_db'],
 a2a_nlos_exponent=a2a.NLOS_MODELS[c.NLOS_A2A_MODEL]['path_loss_exponent'],
 a2a_nlos_extra_loss_db=a2a.NLOS_MODELS[c.NLOS_A2A_MODEL]['excess_loss_db'],
 default_routing_protocol=c.ROUTING_PROTOCOL,
 default_mac_protocol=c.MAC_PROTOCOL,
 default_channel_mode=c.CHANNEL_MODE,
 channel_snapshot_interval_us=round(c.CHANNEL_SNAPSHOT_INTERVAL),
 channel_snapshot_displacement_m=float(c.CHANNEL_SNAPSHOT_DISPLACEMENT),
 default_payload_bytes=c.AVERAGE_PAYLOAD_LENGTH//8,
)
radio['us_per_byte']=round(8e6/c.BIT_RATE)
radio['a2a_reference_gain_1m']=(radio['light_speed_m_s']/(4*math.pi*radio['frequency_hz']))**2
radio['a2a_nlos_loss_linear']=10**(-radio['a2a_nlos_extra_loss_db']/10)
print(json.dumps(radio,sort_keys=True))
"""
 snapshot=json.loads(_checked([sys.executable,'-c',program],UPSTREAM))
 jitter_min,jitter_max=_jitter_from_ast()
 snapshot['hello_jitter_min_us']=jitter_min
 snapshot['hello_jitter_max_us']=jitter_max
 snapshot['feed_packet_poll_us']=_feed_packet_poll_from_ast()
 snapshot['dsdv_waiting_poll_us']=_dsdv_waiting_poll_from_ast()
 chan_choices,overlap_limit,seed_offset=_source_channel_contract_from_ast()
 snapshot['channel_choices_80211b']=chan_choices
 snapshot['channel_overlap_delta_limit']=overlap_limit
 snapshot['channel_seed_addend']=seed_offset
 assert snapshot['source_pin']==head
 for name in ('difs_us','sifs_us','slot_us','cw_min','max_retx','queue_cap','us_per_byte',
              'ack_airtime_us','hello_interval_us','lower_header_us','hello_airtime_us'):
  assert type(snapshot[name]) is int
 return snapshot,hashes


def render_module(source: dict, hashes: dict) -> str:
 return (
  '"""AUTOGENERATED by scripts/gpu/generate_v311_uavnetsim_source.py. DO NOT EDIT.\n'
  'Borrowed PHY/MAC/A2A source of truth: pinned original UavNetSim modules.\n'
  'Run --check before V311 simulation. Project-only DS/GCS extensions live elsewhere.\n'
  '"""\n'
  'from __future__ import annotations\n'
  'from types import MappingProxyType\n\n'
  f'SOURCE_PIN = {source["source_pin"]!r}\n'
  'SOURCE = MappingProxyType('+pprint.pformat(source,sort_dicts=True,width=104)+')\n'
  'SOURCE_HASHES = MappingProxyType('+pprint.pformat(hashes,sort_dicts=True,width=104)+')\n'
 )


def main(argv:list[str]|None=None)->int:
 parser=argparse.ArgumentParser()
 parser.add_argument('--check',action='store_true',help='Fail if source or generated snapshot changed')
 args=parser.parse_args(argv)
 try:
  values,hashes=build_snapshot()
  wanted=render_module(values,hashes)
  if args.check:
   if not OUTPUT.exists() or OUTPUT.read_text()!=wanted:
    print(f'FAILED: stale/missing generated config; run {__file__} to regenerate',file=sys.stderr)
    return 2
   print('V311_UPSTREAM_SOURCE_CHECK_PASS',values['source_pin'],len(hashes),'sha256=',hashlib.sha256(wanted.encode()).hexdigest())
  else:
   OUTPUT.parent.mkdir(parents=True,exist_ok=True)
   OUTPUT.write_text(wanted)
   print('V311_UPSTREAM_SOURCE_GENERATED',OUTPUT,'sha256=',hashlib.sha256(wanted.encode()).hexdigest())
  return 0
 except (OSError,RuntimeError,ValueError,AssertionError) as exc:
  print(f'V311_SOURCE_FAILURE: {exc}',file=sys.stderr)
  return 2


if __name__=='__main__':
 raise SystemExit(main())
