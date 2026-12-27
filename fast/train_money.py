"""Self-play for the money game: everyone pays their cards left and gets back a quarter of the pot.

python train_money.py <win bonus in cards> <rounds> <tag> <start net> [threads]
Reward = pot / 4 - own cards left + bonus * (won - 1/4), which adds up to zero over the table. Bonus 0 is pure money.
"""
import model as M,torch,subprocess,numpy as np,sys,time,copy,os
from torch import nn
D='run/'; X='target/release/fast'; B,IT,TAG,T0=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]; torch.set_num_threads(int(sys.argv[5]) if len(sys.argv)>5 else 4)
SEED=int(1000*B)+31; rng=np.random.default_rng(SEED); torch.manual_seed(SEED); S='s:40:0.06:0'; t0=time.time(); BS=4096; SCALE=4
def sh(*a): return subprocess.run([X,*map(str,a)],capture_output=True,text=True,check=True).stdout
def log(*a): print(f'{time.time()-t0:6.0f}s',*a,flush=True)
v=np.fromfile(T0,'<f4'); net=M.Net(int(v[0]),int(v[1])); i=2
for l in net.m:
    if isinstance(l,nn.Linear):
        a,b=l.weight.shape; l.weight.data=torch.tensor(v[i:i+a*b].reshape(b,a).T.copy()); i+=a*b; l.bias.data=torch.tensor(v[i:i+a].copy()); i+=a
nn.init.zeros_(net.m[-1].weight); nn.init.zeros_(net.m[-1].bias)  # keep what it learned to see, relearn what it wants
opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); ema=copy.deepcopy(net)
def reward(R): own,oth=R[:,56].astype(np.float32),R[:,57].astype(np.float32); return (own+oth)/4-own+B*((own==0)-.25)
def once(R,lr):
    ix=rng.permutation(len(R)); steps=len(R)//BS; tot=0
    for g in opt.param_groups: g['lr']=lr
    for i in range(steps):
        r=R[np.sort(ix[i*BS:i*BS+BS])]; l=nn.functional.mse_loss(net(M.feats(r)[0]),torch.from_numpy(reward(r)/SCALE)); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); tot+=l.item()
        with torch.no_grad():
            for p,q in zip(ema.parameters(),net.parameters()): p.lerp_(q,0.004)
    return tot/steps
def gen(bots,g,seed):
    f=f'{D}{TAG}.bin'; sh('gen',','.join(bots),g,seed,0.02,f); r=M.load(f); os.remove(f); return r
W='n:'+T0; f=None
for it in range(IT+1):
    lr=1e-3 if it<4 else 5e-4*(1-it/IT)+3e-5
    if it==0: bots,g=[W,W,S,'rule','rule','basic'],200000
    else: bots,g=['n:'+f]*5+[f'n:{D}{TAG}_{max(0,it-1-int(rng.integers(1,8)))}.net',W,S,'rule','basic'],100000
    l=once(gen(bots,g,SEED*10000+it),lr); f=f'{D}{TAG}_{it}.net'; ema.dump(f)
    if it%4==0:
        log(f'round {it} loss %.4f'%l)
        for o in (W,'rule','basic',f'n:{D}{TAG}_{max(0,it-4)}.net'): print('   ',sh('n:'+f,o,16000,7).strip(),flush=True)
