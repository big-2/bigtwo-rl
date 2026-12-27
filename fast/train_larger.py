"""Self-play where every recorded position is used about once, so the network cannot memorise games."""
import model as M,torch,subprocess,numpy as np,sys,time,copy,re,os
D='run/'; X='target/release/fast'; torch.set_num_threads(4); rng=np.random.default_rng(0)
W,IT,T0,TAG=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]; S='s:40:0.06:0'; t0=time.time(); BS=4096
def sh(*a): return subprocess.run([X,*map(str,a)],capture_output=True,text=True,check=True).stdout
def pct(h,o,g=20000,seed=7): return float(re.search(r'([\d.]+)%',sh(h,o,g,seed)).group(1))
def log(*a): print(f'{time.time()-t0:6.0f}s',*a,flush=True)
net=M.Net(W); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); ema=copy.deepcopy(net); bce=torch.nn.BCEWithLogitsLoss()
def once(R,lr0,lr1):
    ix=rng.permutation(len(R)); steps=len(R)//BS; tot=0
    for i in range(steps):
        for g in opt.param_groups: g['lr']=lr0+(lr1-lr0)*i/steps
        x,y=M.feats(R[np.sort(ix[i*BS:i*BS+BS])]); l=bce(net(x),y); opt.zero_grad(); l.backward(); opt.step(); tot+=l.item()
        with torch.no_grad():
            for p,q in zip(ema.parameters(),net.parameters()): p.lerp_(q,0.002)
    return tot/steps
def gen(bots,g,seed):
    f=f'{D}{TAG}.bin'; sh('gen',','.join(bots),g,seed,0.02,f); r=M.load(f); os.remove(f); return r
def ev(f): return 'vs strat',pct('n:'+f,S),'vs rule',pct('n:'+f,'rule'),'vs basic',pct('n:'+f,'basic')
N0=int(sys.argv[5])
for i in range(N0):
    l=once(gen(['n:'+T0]*5+[S,'rule','basic'],200000,7000+i),1e-3*(1-i/N0)+1e-4,1e-3*(1-(i+1)/N0)+1e-4)
f=f'{D}{TAG}_0.net'; ema.dump(f); log('it0 loss %.4f'%l,*ev(f))
for it in range(1,IT+1):
    lr=3e-4*(1-it/IT)+3e-5; old=f'n:{D}{TAG}_{max(0,it-1-int(rng.integers(0,6)))}.net'
    l=once(gen(['n:'+f]*5+[S,'rule','basic',old],150000,8000+it),lr,lr); f=f'{D}{TAG}_{it}.net'; ema.dump(f)
    if it%3==0: log(f'it{it} loss %.4f'%l,*ev(f))
