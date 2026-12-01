"""V196 opt-in CUDA FP16 observation-only ring replay for *synchronous* GPU worlds.

Full FP32 states are reconstructed from FP16 observations upon minibatch sample.
A transition's next observation lives in its *successor's* observation slot
when equal, or in a sparse final_observation pool on reset/discontinuity.
The newest vector step is temporarily held in a pending-next buffer. This
preserves pre-auto-reset terminal next_obs; no next-state aliasing, no disk IO.

NO optimistic speedup/memory claims: report actual allocated_bytes; fail closed
if sparse final pool is full or CPU/GPU budget is not available.
This is a storage quantization ablation, not FP32 bit-identical replay.
"""
from __future__ import annotations
import math
import torch


def compact_bytes(capacity:int,envs:int,obs_dim:int=553,agents:int=6,
                  final_capacity:int=65536,*,obs_storage_dtype:str='fp16')->int:
    if (not all(type(x) is int and x>0 for x in (capacity,envs,obs_dim,agents,final_capacity))
        or capacity%envs or capacity<2*envs):
        raise ValueError('Compact replay requires integer capacity divisible by envs, >=2 vector steps')
    if obs_storage_dtype not in ('fp16','fp32'):
        raise ValueError('obs_storage_dtype must be fp16 or fp32')
    obs=agents*obs_dim
    obs_bytes=2 if obs_storage_dtype=='fp16' else 4
    # Main obs FP16 or exact FP32, actions FP32, destinations int64, scalar reward/terminated fp32,
    # next slot ptr int32, sparse ptr int32, pending ptr int32, discriminator uint8;
    # sparse terminal obs FP16 and exactly one pending vector of next observations.
    per_entry=obs*obs_bytes+agents*2*4+agents*8+2*4+3*4+1
    return capacity*per_entry+final_capacity*obs*obs_bytes+envs*obs*obs_bytes


class CudaCompactReplay:
    """Raw-only replay. A caller must insert exactly E worlds in stable order."""
    def __init__(self,capacity,observation_shape,state_dim,seed=44,device='cuda:1',
                 continuous_dim=2,*,final_capacity=65536,envs=None,
                 obs_storage_dtype:str='fp16'):
        if envs is None:raise ValueError('Must supply the fixed number of vectorized environments')
        agents,obs_dim=map(int,observation_shape)
        if agents!=6 or continuous_dim!=2 or state_dim!=agents*obs_dim:
            raise ValueError('Non-canonical replay observation/action dimensions')
        compact_bytes(capacity,envs,obs_dim,agents,final_capacity,
                      obs_storage_dtype=obs_storage_dtype)
        self.obs_storage_dtype=obs_storage_dtype
        self.obs_torch_dtype=(torch.float16 if obs_storage_dtype=='fp16' else torch.float32)
        self.capacity=int(capacity);self.envs=int(envs);self.index=0;self.size=0
        self.device=torch.device(device)
        if self.device.type not in ('cuda','cpu'):
            raise ValueError('Only in-memory CPU or CUDA storage supported')
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA storage requested without CUDA')
        self.storage_location=str(self.device)
        self.rng=torch.Generator(device=self.device).manual_seed(int(seed))
        self.data={
            'observation':torch.empty((capacity,agents,obs_dim),device=self.device,dtype=self.obs_torch_dtype),
            'continuous':torch.empty((capacity,agents,2),device=self.device,dtype=torch.float32),
            'destination':torch.empty((capacity,agents),device=self.device,dtype=torch.int64),
            'reward':torch.empty(capacity,device=self.device,dtype=torch.float32),
            'terminated':torch.empty(capacity,device=self.device,dtype=torch.float32),
        }
        self._kind=torch.full((capacity,),255,device=self.device,dtype=torch.uint8)
        self._next=torch.full((capacity,),-1,device=self.device,dtype=torch.int32)
        self._sparse_ref=torch.full((capacity,),-1,device=self.device,dtype=torch.int32)
        self._pending_ref=torch.full((capacity,),-1,device=self.device,dtype=torch.int32)
        self._pending_next=torch.empty((envs,agents,obs_dim),device=self.device,dtype=self.obs_torch_dtype)
        self._sparse=torch.empty((final_capacity,agents,obs_dim),device=self.device,dtype=self.obs_torch_dtype)
        self._sparse_next=0
        self._free=[]
        self._previous_slots=None
        self.final_capacity=final_capacity
        self._validated=False
        self._scratch_arange=torch.arange(envs,device=self.device)
        self.final_obs_peak=0
        self._allocated_bytes=sum(t.numel()*t.element_size() for t in (
            *self.data.values(),self._kind,self._next,self._sparse_ref,
            self._pending_ref,self._pending_next,self._sparse))
        if self._allocated_bytes!=compact_bytes(
                capacity,envs,obs_dim,agents,final_capacity,
                obs_storage_dtype=obs_storage_dtype):
            raise RuntimeError('Compact replay memory accounting mismatch')

    @property
    def allocated_bytes(self):return self._allocated_bytes

    def __len__(self):return self.size

    def _finalize_pending(self,current_obs,next_idx):
        old=self._previous_slots
        if old is None:return
        # Exact comparison in STORED FP16 precision (not original FP32).
        # FP32 mode must preserve even signed-zero/NaN bit patterns in next_obs.
        # Never alias +0 to -0 or two different NaN payloads to one slot.
        if self.obs_storage_dtype=='fp32':
            identical=(self._pending_next.view(torch.int32)==current_obs.view(torch.int32)).flatten(1).all(1)
        else:
            identical=(self._pending_next==current_obs).flatten(1).all(1)
        broken=torch.nonzero(~identical,as_tuple=False).flatten()
        broken_ids=broken.cpu().tolist()  # Small synchronization, <= one vector batch.
        self._next[old]=next_idx.to(torch.int32)
        self._kind[old]=1
        if broken_ids:
            alloc=[]
            for _ in broken_ids:
                if self._free:alloc.append(self._free.pop())
                elif self._sparse_next<self.final_capacity:
                    alloc.append(self._sparse_next);self._sparse_next+=1
                else:raise MemoryError('Sparse final_obs pool exhausted: cannot discard terminal next states')
            ids=torch.as_tensor(broken_ids,device=self.device,dtype=torch.long)
            slots=torch.as_tensor(alloc,device=self.device,dtype=torch.long)
            self._sparse[slots]=self._pending_next[ids]
            self._sparse_ref[old[ids]]=slots.int()
            self._kind[old[ids]]=2
            self.final_obs_peak=max(self.final_obs_peak,self._sparse_next-len(self._free))

    def add_batch(self,observation,state,action,reward,next_observation,next_state,terminated):
        n=len(reward)
        if n!=self.envs:raise ValueError('Fixed E world count required for interleaved successor ring')
        if state.shape!=(n,observation[0].numel()) or next_state.shape!=state.shape:
            raise ValueError('Invalid observation/state shapes')
        if not self._validated:
            if (not torch.equal(state,observation.reshape(n,-1))
                or not torch.equal(next_state,next_observation.reshape(n,-1))):
                raise ValueError('State/next_state do not flatten observations')
            self._validated=True
        encoded=torch.as_tensor(observation,device=self.device,dtype=self.obs_torch_dtype)
        new_idx=(self._scratch_arange+self.index)%self.capacity
        # The last-step pending next_obs is resolved from current (post-reset)
        # observations, before overwriting old ring entries on wrap.
        self._finalize_pending(encoded,new_idx)
        # Release sparse slots belonging to overwritten oldest transitions.
        old_refs=self._sparse_ref[new_idx].cpu().tolist()
        self._free.extend(x for x in old_refs if x>=0)
        self.data['observation'][new_idx]=encoded
        self.data['continuous'][new_idx]=torch.as_tensor(action.continuous,device=self.device,dtype=torch.float32)
        self.data['destination'][new_idx]=torch.as_tensor(action.destination,device=self.device,dtype=torch.int64)
        self.data['reward'][new_idx]=torch.as_tensor(reward,device=self.device,dtype=torch.float32)
        self.data['terminated'][new_idx]=torch.as_tensor(terminated,device=self.device,dtype=torch.float32)
        self._pending_next.copy_(torch.as_tensor(next_observation,device=self.device,dtype=self.obs_torch_dtype))
        self._kind[new_idx]=0
        self._next[new_idx]=-1
        self._sparse_ref[new_idx]=-1
        self._pending_ref[new_idx]=self._scratch_arange.int()
        self._previous_slots=new_idx
        self.index=(self.index+n)%self.capacity
        self.size=min(self.capacity,self.size+n)

    def sample(self,batch_size,target_device=None):
        if batch_size<1 or batch_size>self.size:raise ValueError('Invalid batch size')
        if target_device is not None and torch.device(target_device)!=self.device:
            raise ValueError('Zero-copy replay must share learner device')
        idx=torch.randint(self.size,(batch_size,),device=self.device,generator=self.rng)
        codes=self._kind[idx]
        if bool((codes>2).any().item()):raise RuntimeError('Uninitialized/missing next_obs reference')
        original=self.data['observation'][idx]
        successor=torch.empty_like(original)
        k=(codes==0)
        if bool(k.any().item()):
            successor[k]=self._pending_next[self._pending_ref[idx[k]].long()]
        k=(codes==1)
        if bool(k.any().item()):
            successor[k]=self.data['observation'][self._next[idx[k]].long()]
        k=(codes==2)
        if bool(k.any().item()):
            successor[k]=self._sparse[self._sparse_ref[idx[k]].long()]
        out={name:values[idx] for name,values in self.data.items() if name!='observation'}
        out['observation']=original.float()
        out['next_observation']=successor.float()
        out['state']=out['observation'].reshape(batch_size,-1)
        out['next_state']=out['next_observation'].reshape(batch_size,-1)
        return out
