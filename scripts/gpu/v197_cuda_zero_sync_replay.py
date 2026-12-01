"""EXPERIMENTAL V197 sync-free GPU sparse-final pool; opt-in only.

Unlike the proposed unchecked ring allocator, the GPU free stack checks capacity
and recycles sparse rows only when their owning replay transitions are evicted.
CUDA asserts fail asynchronously (poison the CUDA context on violation).  CPU
asserts raise MemoryError/RuntimeError synchronously for regression tests.
"""
from __future__ import annotations
import torch
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay,compact_bytes


def compact_bytes_zero_sync(capacity:int,envs:int,obs_dim:int=553,agents:int=6,final_capacity:int=65536)->int:
    return (compact_bytes(capacity,envs,obs_dim,agents,final_capacity)
            + agents*obs_dim*2 + (final_capacity+1)*4 + 4*8)


class CudaZeroSyncCompactReplay(CudaCompactReplay):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # One additional sink row permits fixed-shape stores without CUDA nonzero.
        # The sink is never indexed by a live replay transition.
        self._sparse=torch.empty((self.final_capacity+1,*self.data['observation'].shape[1:]),
                                 device=self.device,dtype=torch.float16)
        self._free_slots=torch.zeros(self.final_capacity+1,device=self.device,dtype=torch.int32)
        self._free_count=torch.zeros((),device=self.device,dtype=torch.int64)
        self._fresh_count=torch.zeros((),device=self.device,dtype=torch.int64)
        self._active_count=torch.zeros((),device=self.device,dtype=torch.int64)
        self._peak_count=torch.zeros((),device=self.device,dtype=torch.int64)
        self._allocated_bytes=compact_bytes_zero_sync(self.capacity,self.envs,
                         self.data['observation'].shape[-1],
                         self.data['observation'].shape[1],self.final_capacity)

    @property
    def final_obs_peak(self):
        # For reporting ONLY. Reading this intentionally synchronizes GPU.
        return int(self._peak_count.item())

    @final_obs_peak.setter
    def final_obs_peak(self,value):
        # Original parent constructor initializes this legacy host counter.
        pass

    def _assert_valid(self,ok,what:str):
        if self.device.type=='cpu':
            if not bool(ok):
                if what=='sparse_capacity':raise MemoryError('Sparse final_obs pool exhausted')
                raise RuntimeError(f'GPU free-stack invariant: {what}')
        else:
            # No GPU -> CPU scalar read, graph break, .nonzero() or boolean indexing.
            torch._assert_async(ok,what)

    @torch.no_grad()
    def _release_evicted(self,new_idx):
        refs=self._sparse_ref[new_idx]
        occupied=refs>=0
        offsets=occupied.to(torch.int64).cumsum(0)-1
        locations=self._free_count+offsets
        self._assert_valid((~occupied | ((locations>=0)&(locations<self.final_capacity))).all(),
                           'free_stack_capacity')
        dst=torch.where(occupied,locations,self.final_capacity)
        self._free_slots[dst]=torch.where(occupied,refs,0).to(torch.int32)
        count=occupied.to(torch.int64).sum()
        self._free_count.add_(count)
        self._active_count.sub_(count)

    @torch.no_grad()
    def _finalize_pending(self,current_obs,next_idx):
        old=self._previous_slots
        if old is None:return
        broken=~(self._pending_next==current_obs).flatten(1).all(1)
        offsets=broken.to(torch.int64).cumsum(0)-1
        from_free=offsets<self._free_count
        stack_idx=(self._free_count-1-offsets).clamp(0,self.final_capacity)
        recycled=self._free_slots[stack_idx].to(torch.int64)
        fresh=self._fresh_count+(offsets-self._free_count)
        slots=torch.where(from_free,recycled,fresh)
        self._assert_valid((~broken | ((slots>=0)&(slots<self.final_capacity))).all(),
                           'sparse_capacity')
        store=torch.where(broken,slots,self.final_capacity)
        self._sparse[store]=self._pending_next
        self._next[old]=next_idx.to(torch.int32)
        self._sparse_ref[old]=torch.where(broken,slots,-1).to(torch.int32)
        self._kind[old]=torch.where(broken,2,1).to(torch.uint8)
        count=broken.to(torch.int64).sum()
        reused=torch.minimum(count,self._free_count)
        self._free_count.sub_(reused)
        self._fresh_count.add_(count-reused)
        self._active_count.add_(count)
        self._peak_count.copy_(torch.maximum(self._peak_count,self._active_count))

    @torch.no_grad()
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
        encoded=torch.as_tensor(observation,device=self.device,dtype=torch.float16)
        new_idx=(self._scratch_arange+self.index)%self.capacity
        # Free evicted sparse entries FIRST; a full pool must be able to reuse
        # just-evicted entries during the very same vector step.
        self._release_evicted(new_idx)
        self._finalize_pending(encoded,new_idx)
        self.data['observation'][new_idx]=encoded
        self.data['continuous'][new_idx]=torch.as_tensor(action.continuous,device=self.device,dtype=torch.float32)
        self.data['destination'][new_idx]=torch.as_tensor(action.destination,device=self.device,dtype=torch.int64)
        self.data['reward'][new_idx]=torch.as_tensor(reward,device=self.device,dtype=torch.float32)
        self.data['terminated'][new_idx]=torch.as_tensor(terminated,device=self.device,dtype=torch.float32)
        self._pending_next.copy_(torch.as_tensor(next_observation,device=self.device,dtype=torch.float16))
        self._kind[new_idx]=0
        self._next[new_idx]=-1
        self._sparse_ref[new_idx]=-1
        self._pending_ref[new_idx]=self._scratch_arange.int()
        self._previous_slots=new_idx
        self.index=(self.index+n)%self.capacity
        self.size=min(self.capacity,self.size+n)

    @torch.no_grad()
    def sample(self,batch_size,target_device=None):
        if batch_size<1 or batch_size>self.size:raise ValueError('Invalid batch size')
        if target_device is not None and torch.device(target_device)!=self.device:
            raise ValueError('Zero-copy replay must share learner device')
        idx=torch.randint(self.size,(batch_size,),device=self.device,generator=self.rng)
        kinds=self._kind[idx]
        self._assert_valid((kinds<=2).all(),'missing_next_obs_reference')
        original=self.data['observation'][idx]
        pending=self._pending_next[self._pending_ref[idx].clamp_min(0).long()]
        successor_ring=self.data['observation'][self._next[idx].clamp_min(0).long()]
        sparse=self._sparse[self._sparse_ref[idx].clamp_min(0).long()]
        successor=torch.where((kinds==0)[:,None,None],pending,
                          torch.where((kinds==1)[:,None,None],successor_ring,sparse))
        out={name:values[idx] for name,values in self.data.items() if name!='observation'}
        out['observation']=original.float()
        out['next_observation']=successor.float()
        out['state']=out['observation'].reshape(batch_size,-1)
        out['next_state']=out['next_observation'].reshape(batch_size,-1)
        return out
