"""Observable process+system resource samples; no optimizer/environment mutation.

nvidia-smi reports total device VRAM usage (including CUDA context, Warp and
other processes), not PyTorch process allocation. Peaks are observed maxima at
the sampling interval, not guaranteed instantaneous HW maxima.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import time


def parse_nvidia_smi(raw: str) -> list[dict]:
    rows=[]
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts=[v.strip() for v in line.split(",")]
        if len(parts)!=6:
            raise ValueError("Malformed nvidia-smi row")
        i,name,uuid,used,total,util=parts
        if not name or not uuid:
            raise ValueError("Missing GPU identifier")
        values=[float(used),float(total),float(util)]
        if not all(math.isfinite(v) for v in values) or values[0]<0 or values[1]<=0 or not 0<=values[2]<=100:
            raise ValueError("Invalid GPU memory/utilization sample")
        # GPU UUID is deliberately omitted from public HF resource logs.
        rows.append(dict(index=int(i),name=name,
            memory_used_mib=values[0],memory_total_mib=values[1],
            utilization_pct=values[2]))
    indexes=[r["index"] for r in rows]
    if len(set(indexes))!=len(indexes):
        raise ValueError("Duplicate nvidia-smi GPU index")
    return sorted(rows,key=lambda r:r["index"])


def parse_proc_status(status: str) -> dict:
    vals={}
    for line in status.splitlines():
        if line.startswith(("VmRSS:","VmHWM:")):
            label,amount,*rest=line.split()
            if not rest or rest[0]!="kB":
                raise ValueError("Unexpected /proc status units")
            vals["rss_mib" if label=="VmRSS:" else "peak_rss_mib"]=float(amount)/1024
    if "rss_mib" not in vals:
        raise RuntimeError("Process RSS unavailable")
    if "peak_rss_mib" not in vals:
        vals["peak_rss_mib"]=vals["rss_mib"]
    return vals


def parse_meminfo(data: str) -> dict:
    vals={}
    for line in data.splitlines():
        parts=line.split()
        if len(parts)>=3 and parts[0] in ("MemTotal:","MemAvailable:"):
            if parts[2]!="kB":
                raise ValueError("Unexpected /proc/meminfo units")
            vals[parts[0]]=int(parts[1])
    if set(vals)!=set(("MemTotal:","MemAvailable:")):
        raise RuntimeError("Missing system memory stats")
    total=vals["MemTotal:"]/1024
    used=(vals["MemTotal:"]-vals["MemAvailable:"])/1024
    if not 0<=used<=total:
        raise ValueError("Invalid host memory")
    return dict(ram_used_mib=used,ram_total_mib=total)


def _cpu_state():
    parts=Path("/proc/stat").read_text().splitlines()[0].split()
    if parts[0]!="cpu":
        raise RuntimeError("Missing aggregate CPU line")
    values=[int(v) for v in parts[1:9]]
    return sum(values),values[3]+values[4]


def _proc_ticks(pid):
    s=Path(f"/proc/{pid}/stat").read_text()
    fields=s.rsplit(")",1)[1].strip().split()
    return int(fields[11])+int(fields[12])


def latest_vector_step(progress_path: Path) -> int:
    if not progress_path.exists():
        return 0
    with progress_path.open("rb") as fp:
        fp.seek(0,2)
        size=fp.tell()
        fp.seek(max(0,size-16384))
        content=fp.read()
    if not content.endswith(b"\n"):
        content=content[:content.rfind(b"\n")+1]
    for line in reversed(content.splitlines()):
        try:
            value=json.loads(line)["vector_step"]
            return int(value) if int(value)>=0 else 0
        except (ValueError,KeyError,TypeError):
            continue
    return 0


class ResourcePeaks:
    def __init__(self):
        self.gpu_peak={}
        self.host_ram_peak=0.0
        self.process_rss_peak=0.0
        self.samples=0

    def add_gpu(self,values):
        for r in values:
            key=r["index"]
            self.gpu_peak[key]=max(self.gpu_peak.get(key,0.0),
                                   float(r["memory_used_mib"]))

    def update(self,row):
        self.samples+=1
        self.add_gpu(row["gpu"])
        self.host_ram_peak=max(self.host_ram_peak,row["host"]["ram_used_mib"])
        self.process_rss_peak=max(self.process_rss_peak,row["process"]["peak_rss_mib"])

    def summary(self):
        return dict(samples=self.samples,
            gpu_peak_observed_mib={str(k):v for k,v in sorted(self.gpu_peak.items())},
            host_ram_peak_observed_mib=self.host_ram_peak,
            process_rss_peak_mib=self.process_rss_peak,
            sampling_scope="nvidia-smi device-wide; proc PID; observed peaks")


class ResourceSampler:
    """Call sample() from supervising launcher, every interval, without trainer hooks."""

    def __init__(self, *, pid:int, result:Path, envs:int,
                 sample_period_sec:float=2.0):
        if pid<=0 or envs<=0 or sample_period_sec<=0:
            raise ValueError("Invalid sampler settings")
        self.pid=int(pid)
        self.envs=int(envs)
        self.result=Path(result)
        self.interval=float(sample_period_sec)
        self.log=self.result.with_suffix(".resources.jsonl")
        if self.log.exists():
            raise FileExistsError("Refuse overwrite of resource observations")
        self.log.parent.mkdir(parents=True,exist_ok=True)
        self.writer=self.log.open("x",encoding="utf-8",buffering=1)
        self.progress=self.result.with_suffix(".progress.jsonl")
        self.peaks=ResourcePeaks()
        self.last_t=None
        self.last_proc_ticks=None
        self.last_cpu=None
        self.gpu_poll_errors=0

    def sample(self):
        now=time.monotonic()
        proc=Path(f"/proc/{self.pid}")
        if not proc.exists():
            return None
        stat=parse_proc_status((proc/"status").read_text())
        ticks=_proc_ticks(self.pid)
        cpus=_cpu_state()
        host=parse_meminfo(Path("/proc/meminfo").read_text())
        if self.last_t is not None:
            dt=now-self.last_t
            if dt>0:
                stat["cpu_pct_one_core_100"]=((ticks-self.last_proc_ticks)/
                    os.sysconf("SC_CLK_TCK")/dt*100.0)
            delta=cpus[0]-self.last_cpu[0]
            if delta>0:
                host["cpu_pct"]=100*(1.0-(cpus[1]-self.last_cpu[1])/delta)
        self.last_t=now
        self.last_proc_ticks=ticks
        self.last_cpu=cpus
        try:
            process=subprocess.run(["nvidia-smi",
              "--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu",
              "--format=csv,noheader,nounits"],capture_output=True,text=True,
              timeout=max(2.0,min(8.0,self.interval*2)),check=True)
            gpu=parse_nvidia_smi(process.stdout)
        except (OSError,subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError):
            gpu=[]
            self.gpu_poll_errors+=1
        step=latest_vector_step(self.progress)
        row=dict(timestamp_unix_s=time.time(),vector_step=step,
            true_transition_count=step*self.envs,
            gpu=gpu,process=stat,host=host)
        self.peaks.update(row)
        host["ram_peak_observed_mib"]=self.peaks.host_ram_peak
        stat["peak_rss_mib"]=max(stat["peak_rss_mib"],self.peaks.process_rss_peak)
        for device in gpu:
            device["vram_peak_observed_mib"]=self.peaks.gpu_peak[device["index"]]
        self.writer.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
        return row

    def close(self):
        if not self.writer.closed:
            self.writer.flush()
            self.writer.close()
        out=self.result.with_suffix(".resource_summary.json")
        summary=self.peaks.summary()
        summary["gpu_poll_errors"]=self.gpu_poll_errors
        summary["sample_period_sec"]=self.interval
        out.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
        return summary
