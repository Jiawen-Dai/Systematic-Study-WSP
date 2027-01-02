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

def layer(K,d):
    samples=[]
    for i in range(0,N,192): samples.append(patches(batch(i))[::4,::7].reshape(-1,pars[-1][0].shape[0]*9))
    z=torch.cat(samples);del samples
    m=z.mean(0);z-=m; sc=z.square().mean(0).sqrt().clamp_min(.001); z/=sc;D=len(m)
    e,v=torch.linalg.eigh((z.T@z/len(z)).double());e=e.float();v=v.float(); P=v[:,-d:]/(e[-d:]+.06).sqrt()/sc[:,None]; Pw=v/(e+.06).sqrt()/sc[:,None]; del z
    h0=[]; h1=[]; ij=torch.triu_indices(d,d,device='cuda'); r,c=ij
    for flip in range(2):
      for i in range(0,N,192):
        a=patches(batch(i,flip)); b,L,_=a.shape;a=a.reshape(b,2,L//2,D)-m
        u=a@P; h0.append(a.mean(2)@Pw); U=u.transpose(-1,-2)@u/(L//2);h1.append(U[:,:,r,c])
    t=y.repeat(2,1); a=torch.cat(h0);h0.clear();h=torch.cat(h1); h1.clear()
    # linear kernels shared over image regions + separate regional detectors
    wl=Pw@ridge(a.mean(1),t,.04)[0];wk=ridge(a.flatten(1),t,.12)[0].reshape(2,D,10);wr=Pw@wk; del h0
    # centered quadratic regression, separate per-region coefficients
    U=torch.cat((a,h),dim=-1).flatten(1); del h
    w,_=ridge(U,t,.16); del U
    q=w.reshape(2,-1,10)[:,D:].reshape(2,len(r),10);qmat=q.new_zeros(2,10,d,d);qmat[:,:,r,c]=q.transpose(1,2)*.5;qmat=qmat+qmat.transpose(2,3).contiguous();qmat[:,:,torch.arange(d),torch.arange(d)]*=1.0
    # Convert pooled quadratic forms to supervised local axes.
    vlist=[]
    for j in range(10):
      vs=[]
      mats=[qmat[:,j].mean(0)] if K==32 else [qmat[:,j].mean(0),qmat[0,j],qmat[1,j]]
      for mi,mat in enumerate(mats):
        eig,axes=torch.linalg.eigh(mat.double());idx=torch.argsort(eig.abs(),descending=True);vs.append(P@axes[:,idx[:(2 if mi==0 else 1)]].float())
      vlist.append(torch.cat(vs,1))
    if K==32: ww=torch.cat([wl,*vlist,P[:,-2:]],1)
    else: ww=torch.cat([wr[0],wr[1],*vlist,wl[:,:4]],1)
    # normalize, use positive-skew polarity for covariance axes
    sa=[]
    for i in range(0,N,192*7):sa.append((patches(batch(i))[::3,::3].reshape(-1,D)-m)@ww)
    resp=torch.cat(sa); sd=resp.square().mean(0).clamp_min(1e-10).sqrt();skew=(resp/sd).clamp(-5,5).pow(3).mean(0);sgn=torch.where(skew<0,-1.,1.);sgn[:(10 if K==32 else 20)]=1.; ww=ww*(sgn/sd);b=-m@ww-.18; put(ww.T.reshape(K,-1,3,3),b)

def head():
    f=[]
    for flip in range(2):
      for i in range(0,N,192):
        u=batch(i,flip);f.append(F.avg_pool2d(u,2).flatten(1))
    a=torch.cat(f);t=y.repeat(2,1);coef,mu=ridge(a,t,.004);state['fc.weight']=coef.T.contiguous().cpu();state['fc.bias']=(-mu@coef).cpu()
first();layer(32,56);layer(64,64);head();torch.save(state,'programmed.pt')
