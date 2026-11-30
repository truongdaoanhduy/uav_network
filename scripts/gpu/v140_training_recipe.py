"""V140 opt-in training helper: FP32 replay, cosine LR, and torch.compile."""
from __future__ import annotations
import math
from pathlib import Path

NUM_AGENTS=6

def flashsac_cosine_lr(step,total_updates,peak=3e-4,end=1.5e-4,warmup_steps=0,initial=3e-4):
    if not 0<end<=peak or not 0<initial<=peak or step<0 or total_updates<1 or warmup_steps<0:
        raise ValueError("invalid LR schedule")
    if warmup_steps and step<warmup_steps:
        return initial+(peak-initial)*(step+1)/warmup_steps
    progress=max(0.,min(1.,(step-warmup_steps)/max(1,total_updates-warmup_steps-1)))
    return end+(peak-end)*.5*(1+math.cos(math.pi*progress))

def set_optimizer_lr(learner,lr):
    optimizers=list(getattr(learner,"actor_opts",[]))+list(getattr(learner,"critic_opts",[]))
    if getattr(learner,"alpha_opt",None) is not None:optimizers.append(learner.alpha_opt)
    if not optimizers:raise RuntimeError("Missing actor/critic optimizers")
    for opt in optimizers:
        for group in opt.param_groups:group["lr"]=float(lr)
    return len(optimizers)

def compile_network_forwards(learner,mode="default"):
    import torch
    if not hasattr(torch,"compile"):raise RuntimeError("torch.compile unavailable")
    count=0
    for name in ("actors","critics_q1","critics_q2","target_actors","target_q1","target_q2"):
        group=getattr(learner,name,None)
        if group is None:
            if name=="target_actors":continue
            raise RuntimeError("Missing network "+name)
        for module in group:
            module.forward=torch.compile(module.forward,mode=mode,fullgraph=False)
            count+=1
    return count

def replay_bytes(capacity,obs_dim,*,compact=True):
    if capacity<=0 or obs_dim<=0:raise ValueError("invalid replay shape")
    scalar=2*NUM_AGENTS*obs_dim+NUM_AGENTS*2+2
    if not compact:scalar+=2*NUM_AGENTS*obs_dim
    return capacity*(scalar*4+NUM_AGENTS*8)

def host_memory_diagnostics():
    """Report process cgroup headroom, not another tenant's global MemAvailable.

    A Kaggle notebook may show a 30-GiB memory limit while /proc/meminfo
    reports the shared node's global free RAM. Prefer a finite process memory
    cgroup ceiling. Still leave explicit headroom for minibatches and runtime.
    """
    info={}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:","MemAvailable:")):
            k,val,*_=line.split()
            info[k[:-1]]=int(val)*1024
    if "MemAvailable" not in info:
        raise RuntimeError("No MemAvailable")
    info["source"]="host_meminfo"
    info["available_bytes"]=info["MemAvailable"]
    # Cgroup v2 and v1 default mount points are both used in hosted notebooks.
    for name,limit_path,used_path in (
        ("cgroup_v2", Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        ("cgroup_v1", Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
        ("cgroup_v1_root", Path("/sys/fs/cgroup/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory.usage_in_bytes")),
    ):
        try:
            raw=limit_path.read_text().strip()
            if raw=="max":
                continue
            limit=int(raw)
            used=int(used_path.read_text().strip())
        except (OSError, ValueError):
            continue
        # Huge v1 sentinel means unlimited, not a finite quota.
        if (limit<=0 or limit>=(1<<60) or used<0
            or ("MemTotal" in info and limit>info["MemTotal"])):
            # A cgroup ceiling larger than physical memory is not usable RAM.
            continue
        # If cgroup is finite, it is the relevant enforceable process limit.
        # MemAvailable is node-wide on shared clusters and need not match it.
        info.update(source=name,limit_bytes=limit,used_bytes=used,
                    available_bytes=max(0,limit-used))
        break
    return info


def available_host():
    return host_memory_diagnostics()["available_bytes"]

def replay_preflight(*,capacity,obs_dim,device,compact):
    required=replay_bytes(capacity,obs_dim,compact=compact)
    if device=="cpu":
        free=available_host(); reserve=4*1024**3
    elif device.startswith("cuda"):
        import torch
        free=int(torch.cuda.mem_get_info(device)[0]);reserve=6*1024**3
    else:raise ValueError("Bad replay_device")
    report=dict(capacity=capacity,obs_dim=obs_dim,compact=compact,device=device,
        required_gib=required/1024**3,available_gib=free/1024**3,
        reserve_gib=reserve/1024**3,pass_memory=(required+reserve<=free))
    if not report["pass_memory"]:
        raise MemoryError("V140 replay needs %.2f GiB plus %.1f GiB reserve, available %.2f GiB on %s"%(required/1024**3,reserve/1024**3,free/1024**3,device))
    return report

class DerivedStateTensorReplay:
    """Exact FP32 joint transition replay, reconstructing duplicated global state on sample."""
    def __init__(self,capacity,observation_shape,state_dim,seed=44,device="cpu",continuous_dim=2):
        import torch
        from uav_network.algorithms.core.replay import transition_shapes
        if state_dim!=math.prod(observation_shape):raise ValueError("state must equal flatten(obs)")
        self.capacity=int(capacity)
        self.index=self.size=0
        self.device=torch.device(device)
        self.rng=torch.Generator(device=self.device).manual_seed(seed)
        self.pin_memory=False
        self._validated=False
        self.data={}
        for name,shape in transition_shapes(observation_shape,state_dim,continuous_dim).items():
            if name in ("state","next_state"):continue
            self.data[name]=torch.empty((capacity,*shape),device=self.device,dtype=torch.long if name=="destination" else torch.float32)
    @property
    def allocated_bytes(self):
        return sum(x.numel()*x.element_size() for x in self.data.values())
    def __len__(self):return self.size
    def add_batch(self,observation,state,action,reward,next_observation,next_state,terminated):
        import torch
        values=dict(observation=observation,continuous=action.continuous,destination=action.destination,
            reward=reward,next_observation=next_observation,terminated=terminated)
        n=len(reward)
        if n>self.capacity:raise ValueError("Insertion exceeds capacity")
        if not self._validated:
            if state.shape!=(n,math.prod(observation.shape[1:])) or next_state.shape!=state.shape:
                raise ValueError("State shape mismatch")
            if not torch.equal(state,observation.reshape(n,-1)) or not torch.equal(next_state,next_observation.reshape(n,-1)):
                raise ValueError("Cannot reconstruct state exactly")
            self._validated=True
        idx=(torch.arange(n,device=self.device)+self.index)%self.capacity
        for key,value in values.items():
            self.data[key][idx]=torch.as_tensor(value,dtype=self.data[key].dtype,device=self.device)
        self.index=(self.index+n)%self.capacity
        self.size=min(self.capacity,self.size+n)
    def sample(self,batch_size):
        import torch
        if batch_size>self.size:raise ValueError("Not enough replay entries")
        idx=torch.randint(self.size,(batch_size,),device=self.device,generator=self.rng)
        out={name:arr[idx] for name,arr in self.data.items()}
        out["state"]=out["observation"].reshape(batch_size,-1)
        out["next_state"]=out["next_observation"].reshape(batch_size,-1)
        return out
