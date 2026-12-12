"""Uniform FP32 joint-transition ring for the active one-hop trainer."""
import torch

class JointTensorReplayV383:
    def __init__(self,capacity,observation_dim,continuous_dim:int=4,device:str='cpu'):
        if type(capacity) is not int or capacity<1:
            raise ValueError('replay_capacity must be a positive integer')
        if type(continuous_dim) is not int or continuous_dim not in (4,5):
            raise ValueError('Replay continuous dimension must be 4 or 5')
        self.continuous_dim=continuous_dim
        self.device=torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA replay requested but no GPU is available')
        self.capacity,self.observation_dim=capacity,observation_dim
        self.index=self.size=0
        shapes={'observation':(6,observation_dim),'next_observation':(6,observation_dim),
                'continuous':(6,continuous_dim),'one_hot':(6,8),'reward':(),'terminated':()}
        self.data={k:torch.empty((capacity,*v),dtype=torch.float32,device=self.device) for k,v in shapes.items()}
        self.allocated_bytes=sum(v.numel()*v.element_size() for v in self.data.values())

    def __len__(self):
        return self.size

    def add_batch(self,values):
        if set(values)!=set(self.data):
            raise ValueError('Replay transition fields mismatch')
        count=len(values['reward'])
        if count<1:
            raise ValueError('Replay insert must contain at least one transition')
        arrays={k:torch.as_tensor(v).detach().to(device=self.device,dtype=torch.float32) for k,v in values.items()}
        for k,v in arrays.items():
            if v.shape!=(count,*self.data[k].shape[1:]) or not bool(torch.isfinite(v).all()):
                raise ValueError(f'Replay shape/nonfinite transition: {k}')
        start=self.index
        retained=min(count,self.capacity)
        if count>self.capacity:
            start=(start+count-retained)%self.capacity
            arrays={k:v[-retained:] for k,v in arrays.items()}
        first=min(retained,self.capacity-start)
        for k,v in arrays.items():
            self.data[k][start:start+first].copy_(v[:first])
            if retained>first:self.data[k][:retained-first].copy_(v[first:])
        self.index=(self.index+count)%self.capacity
        self.size=min(self.capacity,self.size+count)

    def sample(self,batch_size,rng):
        if type(batch_size) is not int or not 1<=batch_size<=self.size:
            raise ValueError('Not enough replay transitions for batch')
        ix=torch.as_tensor(rng.choice(self.size,size=batch_size,replace=False),dtype=torch.long,device=self.device)
        return {k:v.index_select(0,ix) for k,v in self.data.items()}

    def state_dict(self):
        return {'capacity':self.capacity,'observation_dim':self.observation_dim,
            **({'continuous_dim':self.continuous_dim} if self.continuous_dim!=4 else {}),
            'index':self.index,'size':self.size,
            'data':{k:v[:self.size].detach().cpu().clone() for k,v in self.data.items()}}

    def load_state_dict(self,saved):
        if (saved['capacity']!=self.capacity or saved['observation_dim']!=self.observation_dim
                or saved.get('continuous_dim',4)!=self.continuous_dim):
            raise ValueError('Replay checkpoint layout mismatch')
        size,index=saved['size'],saved['index']
        if type(size) is not int or type(index) is not int or not 0<=size<=self.capacity or not 0<=index<self.capacity:
            raise ValueError('Replay checkpoint cursor mismatch')
        if size<self.capacity and index!=size:
            raise ValueError('Replay checkpoint size/cursor inconsistent')
        if set(saved['data'])!=set(self.data):
            raise ValueError('Replay checkpoint fields mismatch')
        for k,v in saved['data'].items():
            if v.shape!=(size,*self.data[k].shape[1:]) or v.dtype!=torch.float32 or not bool(torch.isfinite(v).all()):
                raise ValueError(f'Replay checkpoint shape/dtype/nonfinite: {k}')
        for k,v in saved['data'].items():self.data[k][:size].copy_(v.to(device=self.device,dtype=torch.float32))
        self.size,self.index=size,index
