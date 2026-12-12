import numpy as np,warp as wp
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
rng=np.random.default_rng(38607)
N=2048
p=np.zeros((N,3,3),np.float32)
b=np.zeros((N,5),np.float32)
for e in range(N):
    bx,by=rng.uniform(300,650,2)
    hx,hy=rng.uniform(2,70,2)
    bh=float(rng.uniform(40,140))
    b[e]=[bx,by,hx,-hy,bh]
    if e%5==0:
        p[e,0]=[bx-hx-17,by-hy-1,bh/2]
        p[e,1]=[bx+hx+23,by+hy+1,bh/2]
    elif e%5==1:
        p[e,0]=[bx-hx-17,by-hy,bh/2]
        p[e,1]=[bx+hx+23,by+hy,bh/2+np.float32(rng.normal(0,1.e-5))]
    elif e%5==2:
        p[e,0]=[bx-hx-2*hx,by-hy-2*hy,bh/2]
        p[e,1]=[bx+hx+4*hx,by+hy+3*hy,bh/2]
    elif e%5==3:
        p[e,0]=[bx+hx+rng.uniform(1,100),by+rng.uniform(-2,2),bh/2]
        p[e,1]=[bx-hx-rng.uniform(1,100),by+rng.uniform(-2,2),bh/2]
    else:
        p[e,0]=[bx+rng.normal(0,90),by+rng.normal(0,90),bh+rng.normal(0,20)]
        p[e,1]=[bx+rng.normal(0,90),by+rng.normal(0,90),bh+rng.normal(0,20)]
    p[e,2]=[bx+rng.normal(0,90),by+rng.normal(0,90),bh+rng.normal(0,20)]
alive=wp.array(np.ones((N,3),np.uint8),dtype=wp.uint8,device='cpu')
bp=wp.array(b,dtype=wp.float32,device='cpu')
pp=wp.array(p,dtype=wp.float32,device='cpu')
black=wp.zeros((1,3),dtype=wp.int32,device='cpu')
for obs in (0,1,2,3,4):
    g=wp.zeros((N,3,3),dtype=wp.float32,device='cpu')
    wp.launch(compute_channel_gain_v67,dim=(N,3),inputs=[pp,alive,bp,black,g,3,1,0,0,20,50.,obs,12.,1,0,2],device='cpu')
    a=g.numpy();bad=np.argwhere(a!=a.transpose(0,2,1))
    print('obstacle_model=',obs,'asym_count=',len(bad),'max_diff=',float(np.abs(a-a.transpose(0,2,1)).max()),flush=True)
    if len(bad):
        e,i,j=bad[0];print('FIRST',int(e),int(i),int(j),'p',p[e].tolist(),'building',b[e].tolist(),'g_ij',float(a[e,i,j]),'g_ji',float(a[e,j,i]),flush=True)
