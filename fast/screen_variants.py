import model as M,torch,numpy as np,sys,copy,time
from torch import nn
V,TH=sys.argv[1],int(sys.argv[2]); torch.set_num_threads(TH); torch.manual_seed(0); rng=np.random.default_rng(0); BS=4096; NC=6
W={'base':512,'pass':512,'wide':1024}[V]; EX=117 if V=='pass' else 0
def extra(R):
    b=R[:,51:56].astype(np.uint64); q=sum(b[:,i]<<np.uint64(8*i) for i in range(5)); X=np.zeros((len(R),117),np.float32); a=np.arange(len(R))
    for j in range(9):
        v=((q>>np.uint64(4*j))&np.uint64(15)).astype(int); k=v<13; X[a[k],13*j+v[k]]=1
    return torch.from_numpy(X)
def F(R):
    x,y=M.feats(R); return (torch.cat([x,extra(R)],1) if EX else x),y
def rd(p,w):
    v=np.fromfile(p,'<f4')[2:]; n=M.Net(w); i=0
    for l in n.m:
        if isinstance(l,nn.Linear):
            a,b=l.weight.shape; l.weight.data=torch.tensor(v[i:i+a*b].reshape(b,a).T.copy()); i+=a*b; l.bias.data=torch.tensor(v[i:i+a].copy()); i+=a
    return n
net=rd('run/b512_30.net',512); L=[l for l in net.m if isinstance(l,nn.Linear)]
if EX:
    l=nn.Linear(M.F+EX,512); l.weight.data=torch.cat([L[0].weight.data,torch.zeros(512,EX)],1); l.bias.data=L[0].bias.data; net.m[0]=l
if W==1024:  # two copies of every unit, outgoing weight split unevenly so the copies can diverge
    o=M.Net(1024); O=[l for l in o.m if isinstance(l,nn.Linear)]; s=None
    for i,(a,b) in enumerate(zip(L,O)):
        w=a.weight.data
        if s is not None: w=torch.cat([w*s,w*(1-s)],1)
        if i<3: w=torch.cat([w,w]); b.bias.data=torch.cat([a.bias.data]*2)
        else: b.bias.data=a.bias.data.clone()
        b.weight.data=w; s=torch.rand(1,512)*.6+.2
    net=o
H=M.load('run/scr/hold.bin')[:1500000]
def ev(n):
    with torch.no_grad(): return np.array([nn.functional.binary_cross_entropy_with_logits(n(x),y).item() for x,y in (F(H[i:i+20000]) for i in range(0,len(H),20000))])
ema=copy.deepcopy(net); opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=1e-4); t0=time.time(); e=ev(net); print(V,'start %.5f'%e.mean(),flush=True)
for c in range(NC):
    R=M.load(f'run/scr/c{c}.bin'); ix=rng.permutation(len(R)); S=len(R)//BS
    for i in range(S):
        for g in opt.param_groups: g['lr']=3e-4*(1-(c+i/S)/NC)+2e-5
        x,y=F(R[np.sort(ix[i*BS:i*BS+BS])]); l=nn.functional.binary_cross_entropy_with_logits(net(x),y); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            for p,q in zip(ema.parameters(),net.parameters()): p.lerp_(q,0.002)
    e=ev(ema); np.save(f'run/scr/{V}.npy',e); ema.dump(f'run/scr/{V}.net'); print(V,c,len(R),'%.5f'%e.mean(),'%.0fs'%(time.time()-t0),flush=True)
