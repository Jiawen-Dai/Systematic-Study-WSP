import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np, torch, math
from torch.nn import functional as F
from inference import normalize_rgb8
from pathlib import Path
torch.set_num_threads(2); torch.manual_seed(202611); torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.set_grad_enabled(False)
x=torch.from_numpy(np.load('/data/train_images.npy')).cuda(); y=F.one_hot(torch.from_numpy(np.load('/data/train_labels.npy')).cuda(),10).float()-.1
N=len(x); state=torch.load('init_zero.pt',weights_only=True); pars=[]
def put(w,b):
    w=w.float().contiguous(); b=b.float().contiguous(); pars.append((w,b)); l='conv'+str(len(pars));state[l+'.weight']=w.cpu();state[l+'.bias']=b.cpu()
def batch(i,flip=0):
    u=normalize_rgb8(x[i:i+192]);u=u.flip([-1]) if flip else u
    for w,b in pars:u=F.avg_pool2d(F.relu(F.conv2d(u,w,b,padding=1)),2)
    return u
def patches(u):return F.unfold(u,3,padding=1).transpose(1,2).contiguous()
def first():
    rgb=torch.tensor([.299,.587,.114]); grid=torch.arange(-1,2).float();yy,xx=torch.meshgrid(grid,grid,indexing='ij');g=torch.exp(-.7*(xx**2+yy**2)); ks=[]
    for j in range(4):ks.append(rgb[:,None,None]*g*(xx*math.cos(math.pi*j/4)+yy*math.sin(math.pi*j/4)))
    lap=-g/g.sum();lap[1,1]+=1
    ks.append(rgb[:,None,None]*lap)
    for c in [rgb, torch.tensor([1.,-1.,0]),torch.tensor([-.5,-.5,1.])]:ks.append(c[:,None,None]*g/g.sum())
    k=torch.stack(ks).cuda(); resp=F.conv2d(normalize_rgb8(x[:768]),k,padding=1);m=resp.mean((0,2,3));sd=resp.std((0,2,3));k=k/sd[:,None,None,None];m=m/sd
    put(torch.cat([k,-k]),torch.cat([-m,m]))
def ridge(a,t,reg):
    n=len(a);mu=a.mean(0);a=a-mu;sd=a.square().mean(0).clamp_min(1e-12).sqrt();a=a/sd
    cov=a.T@a/n;cross=a.T@t/n;cov.diagonal().add_(reg); coef=torch.linalg.solve(cov.double(),cross.double()).float()/sd[:,None];return coef,mu

def teacher(K):
    S=1536; D=pars[-1][0].shape[0]*9
    zs=[];labs=[]
    for i in range(0,N,192):
        a=patches(batch(i))[::3];a=a[:,(i//192)%5::5];zs.append(a.reshape(-1,D));labs.append(y[i:i+192:3,None,:].expand(-1,a.shape[1],-1).reshape(-1,10))
    a=torch.cat(zs);del zs; label=torch.cat(labs).argmax(1);del labs
    m=a.mean(0);a-=m; sc=a.square().mean(0).sqrt().clamp_min(.001);a/=sc
    e,v=torch.linalg.eigh((a.T@a/len(a)).double());e=e.float().clamp_min(0);v=v.float(); P=v/(e+.18).sqrt()/sc[:,None]; z=a@(P*sc[:,None]);del a
    pn=z.norm(dim=1).square().mean().sqrt(); idx=torch.randperm(len(z),device='cuda')[:S]; anchors=F.normalize(z[idx]); H=(P@anchors.T).half();offset=(m@(P@anchors.T)).half()
    def encode(z):
        n=z.norm(dim=-1,keepdim=True);u=z.half()@anchors.half().T;return (u/(.3+.7*n/pn).half()-.48).relu()
    sz=16 if K==32 else 8; coord=torch.arange(sz,device='cuda')+.5;yy,xx=torch.meshgrid(coord,coord,indexing='ij');center=((xx>sz*.24)&(xx<sz*.76)&(yy>sz*.24)&(yy<sz*.76)); mask=torch.stack([center,~center&(yy<sz/2),~center&(yy>=sz/2)]).reshape(3,-1).float();mask=mask/mask.sum(1,keepdim=True); f=[]
    for flip in range(2):
      for i in range(0,N,192):
        inp=patches(batch(i,flip));u=(inp-m)@P;h=encode(u);f.append((mask.half()@h).flatten(1));
    f=torch.cat(f); B,mu=ridge(f.float(),y.repeat(2,1),.18);del f;B=B.reshape(3,S,10)
    # evaluate distributed local evidence, on a sample of training patches
    BB=torch.cat([B.sum(0),B[0]],dim=1);ts=[]
    for xx in z.split(4096):ts.append(encode(xx).float()@BB)
    T=torch.cat(ts);T=(T-T.mean(0))/(T.std(0)+1e-6); ww=[]
    # patchwise conditional first moments for a discriminative part dictionary
    G=(z.T@z/len(z));G.diagonal().add_(.10);inv=torch.linalg.inv(G.double()).float();
    for j in range(10):
        w=inv@(z.T@T[:,j]/len(z));ww.append(w)
        if K==64:ww.append(inv@(z.T@T[:,10+j]/len(z)))
        sj=T[:,j] if K==32 else .65*T[:,j]+.35*T[:,10+j];pos=sj>torch.quantile(sj,.88)
        # angular PCA splits make appearance subclasses rather than more copies of class axes
        zp=z[pos];nz=F.normalize(zp);a=nz-nz.mean(0);e0,v0=torch.linalg.eigh((a.T@a).double());v0=v0.float();t0=a@v0[:,-1];g0=t0>t0.median();
        for side in [~g0,g0]:
            if K==64:
                v1=a[side]@v0[:,-2];o=v1>v1.median();subs=[zp[side][o],zp[side][~o]]
            else:subs=[zp[side]]
            for sub in subs:ww.append(inv@F.normalize(sub,dim=1).mean(0))
    for j in range(K-len(ww)):ww.append(torch.diag(torch.ones(D,device='cuda'))[:,-1-j])
    ww=torch.stack(ww,1); resp=z@ww; sd=resp.std(0).clamp_min(1e-8);ww=(P@ww)/sd; bias=-m@ww-torch.quantile((resp/sd)[::4],.67,dim=0);put(ww.T.reshape(K,-1,3,3),bias)

def head():
    f=[]
    for flip in range(2):
      for i in range(0,N,192):
        u=batch(i,flip);f.append(F.avg_pool2d(u,2).flatten(1))
    a=torch.cat(f);t=y.repeat(2,1);coef,mu=ridge(a,t,.004);state['fc.weight']=coef.T.contiguous().cpu();state['fc.bias']=(-mu@coef).cpu()
first();teacher(32);teacher(64);head();torch.save(state,'programmed.pt')
