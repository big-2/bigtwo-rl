import numpy as np,torch
from torch import nn
F=487; T=torch.from_numpy
def load(p): return np.fromfile(p,np.uint8).reshape(-1,56)
def bits(a): return np.unpackbits(a,axis=-1,bitorder='little')
def feats(R):
    n=len(R); B=bits(R[:,:48].reshape(n,6,8))[:,:,:52]; h,t,mine,o=B[:,0],B[:,1],B[:,2],B[:,3:6]
    X=np.zeros((n,F),np.float32); X[:,:52]=h; X[:,52:104]=t; X[:,104:156]=1-(h|mine|o[:,0]|o[:,1]|o[:,2]); X[:,156:312]=o.reshape(n,156)
    a=np.arange(n); co=13-o.sum(2).astype(int)
    for i in range(3): X[a,312+14*i+co[:,i]]=1
    X[a,354+R[:,48].astype(int)]=1; X[a,358+h.sum(1)]=1
    g=h.reshape(n,13,4); k=g.sum(2)
    X[:,372:424]=(k[:,:,None]>np.arange(4)).reshape(n,52)
    ts=t.sum(1); X[a,424+np.where(ts==5,4,ts)]=1; X[:,429]=R[:,49]
    sc=g.sum(1)
    for s in range(4): X[a,430+14*s+sc[:,s]]=1
    p=k>0; st=np.zeros(n,bool)
    for w in [list(range(i,i+5)) for i in range(8)]+[[0,1,2,11,12],[0,1,2,3,12]]: st|=p[:,w].all(1)
    X[:,486]=st|(sc>=5).any(1)|((k>=3).any(1)&((k>=2).sum(1)>=2))|((k==4).any(1)&(h.sum(1)>=5))
    return T(X),T(R[:,50].astype(np.float32))
class Net(nn.Module):
    def __init__(s,w=256,d=3):
        super().__init__(); s.w,s.d=w,d; L=[];i=F
        for _ in range(d): L+=[nn.Linear(i,w),nn.ReLU()]; i=w
        s.m=nn.Sequential(*L,nn.Linear(i,1))
    def forward(s,x): return s.m(x)[:,0]
    def dump(s,p):
        o=[np.array([s.w,s.d],np.float32)]
        for l in s.m:
            if isinstance(l,nn.Linear): o+=[l.weight.detach().numpy().T.ravel(),l.bias.detach().numpy()]
        np.concatenate(o).astype('<f4').tofile(p)
