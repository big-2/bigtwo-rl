import model as M,torch,subprocess,numpy as np,sys,time,copy,re,os
D='run/'; X='target/release/fast'; torch.set_num_threads(4); rng=np.random.default_rng(0)
W=int(sys.argv[1]); IT=int(sys.argv[2]); S='s:40:0.06:0'; t0=time.time(); T0='run/n256_30.net'
def sh(*a): return subprocess.run([X,*map(str,a)],capture_output=True,text=True,check=True).stdout
def pct(h,o,g=8000,seed=7): return float(re.search(r'([\d.]+)%',sh(h,o,g,seed)).group(1))
net=M.Net(W); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); ema=copy.deepcopy(net); bce=torch.nn.BCEWithLogitsLoss(); step=0
def train(bufs,steps,lr0,lr1,bs=4096):
    global step; R=np.concatenate(bufs); tot=0
    for i in range(steps):
        for g in opt.param_groups: g['lr']=lr0+(lr1-lr0)*i/steps
        x,y=M.feats(R[rng.integers(0,len(R),bs)]); l=bce(net(x),y); opt.zero_grad(); l.backward(); opt.step(); tot+=l.item()
        with torch.no_grad():
            for p,q in zip(ema.parameters(),net.parameters()): p.lerp_(q,0.002)
    return tot/steps
def log(*a): print(f'{time.time()-t0:6.0f}s',*a,flush=True)
for i in range(5):
    if not os.path.exists(f'{D}b{i}.bin'): sh('gen',','.join(['n:'+T0]*5+[S,'rule','basic']),60000,501+i,0.03,f'{D}b{i}.bin')
base=[M.load(f'{D}b{i}.bin') for i in range(5)]; log('data',sum(map(len,base)))
l=train(base,8000,1e-3,5e-5); f=f'{D}n{W}_0.net'; ema.dump(f); log('it0 loss %.4f'%l,'vs strat',pct('n:'+f,S),'vs rule',pct('n:'+f,'rule'),'vs basic',pct('n:'+f,'basic'))
bufs=base[:]
for it in range(1,IT+1):
    o=f'{D}g{W}.bin'; sh('gen',','.join(['n:'+f]*5+[S,'rule','basic',f'n:{D}n{W}_{max(0,it-1-int(rng.integers(0,6)))}.net']),60000,1000+it,0.02,o); bufs=(bufs+[M.load(o)])[-12:]
    l=train(bufs,1800,3e-4,5e-5); f=f'{D}n{W}_{it}.net'; ema.dump(f)
    if it%2==0: log(f'it{it} loss %.4f'%l,'vs strat',pct('n:'+f,S),'vs rule',pct('n:'+f,'rule'),'vs basic',pct('n:'+f,'basic'))
