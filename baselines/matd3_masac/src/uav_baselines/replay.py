"""Small joint-transition CPU ring; terminal observations precede autoreset."""
import torch


class JointReplay:
    def __init__(self, capacity, seed):
        self.capacity=int(capacity);self.size=0;self.position=0;self.data={}
        self.generator=torch.Generator().manual_seed(seed+100000)

    def add(self, transition):
        count=transition['obs'].shape[0]
        if count>self.capacity:raise ValueError('capacity must be at least num_envs')
        if not self.data:
            self.data={k:torch.empty((self.capacity,*v.shape[1:]),dtype=v.dtype)
                       for k,v in transition.items()}
        indices=(torch.arange(count)+self.position)%self.capacity
        for k,v in transition.items():self.data[k][indices]=v.detach().cpu()
        self.position=(self.position+count)%self.capacity
        self.size=min(self.size+count,self.capacity)

    def sample(self, batch):
        if self.size==0:raise RuntimeError('empty replay')
        indices=torch.randint(self.size,(batch,),generator=self.generator)
        return {k:v[indices] for k,v in self.data.items()}

    def written(self):
        return {k:v[:self.size] for k,v in self.data.items()}
