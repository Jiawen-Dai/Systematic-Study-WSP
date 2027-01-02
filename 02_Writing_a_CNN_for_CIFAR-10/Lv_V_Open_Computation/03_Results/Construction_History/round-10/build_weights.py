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
    lap=-g/g.sum();lap[1,1]+=1
    for j in range(3):
        theta=math.pi*j/3;along=xx*math.cos(theta)+yy*math.sin(theta);odd=along*g;even=g*(along**2-(g*along**2).sum()/g.sum());
        for f in [odd,-odd,even,-even]:ks.append(rgb[:,None,None]*f)
    ks.append(rgb[:,None,None]*lap)
    for c in [rgb,torch.tensor([1.,-1.,0]),torch.tensor([-.5,-.5,1.])]:ks.append(c[:,None,None]*g/g.sum())
    k=torch.stack(ks).cuda();resp=F.conv2d(normalize_rgb8(x[:768]),k,padding=1);m=resp.mean((0,2,3));sd=resp.std((0,2,3));k=k/sd[:,None,None,None];m=m/sd;b=-m;b[-3:]+=1.55;put(k,b)
def ridge(a,t,reg):
    n=len(a);f=a.shape[1];mu=a.mean(0,dtype=torch.float32);G=torch.zeros(f,f,device='cuda');h=torch.zeros(f,t.shape[-1],device='cuda')
    for i in range(0,n,3072):
        z=a[i:i+3072].float()-mu;G.addmm_(z.T,z);h.addmm_(z.T,t[i:i+3072]);
    G.diagonal().add_(reg*G.diagonal().clamp_min(1e-8));return torch.linalg.solve(G.double(),h.double()).float(),mu

def broadparts(P,m,sc):
    # A 7x7 neighborhood at stride two spans the next compositional level.
    def bpatch(i,flip=0):
        u=batch(i,flip);u=F.avg_pool2d(F.pad(u,(0,1,0,1)),2,1);return F.unfold(u,7,padding=3,stride=2).transpose(1,2)
    a=[]
    for i in range(0,N,192):a.append(bpatch(i)[::4,::7].reshape(-1,784))
    a=torch.cat(a);mm=a.mean(0);a-=mm;ss=a.std(0).clamp_min(.001);a/=ss;ee,vv=torch.linalg.eigh((a.T@a/len(a)).double());del a;d=80
    PB=vv[:,-d:].float()/ss[:,None]/(ee[-d:].float()+.15).sqrt();idx=torch.triu_indices(d,d,device='cuda');r,c=idx;ff=[]
    for flip in range(2):
        for i in range(0,N,192):
            u=(bpatch(i,flip)-mm)@PB;u=u/(.4+.6*u.square().mean(-1,keepdim=True).clamp_min(1e-6).sqrt());u=u.reshape(-1,2,32,d);Q=u.transpose(-1,-2)@u/32;ff.append(torch.cat([u.mean(2),Q[:,:,r,c]],-1).flatten(1).half())
    h=torch.cat(ff);del ff;w,_=ridge(h,y.repeat(2,1),.40);del h;w=w.reshape(2,-1,10);q=w.new_zeros(2,10,d,d);q[:,:,r,c]=w[:,d:].transpose(1,2)*.5;q=q+q.transpose(-1,-2).contiguous()
    # Factor local pieces of discriminative broad filters in the whitened coordinates of the small patches.
    proj=torch.linalg.pinv(P*sc[:,None]);allparts=[];out=[];mult=P.new_tensor([1,1,2,1,2,1,1]);mult=mult[:,None]*mult[None,:]
    for j in range(10):
        rows=[]
        for t in range(2):
            ee,V=torch.linalg.eigh(q[t,j].double());o=ee.abs().argsort(descending=True)[:5];kernels=PB@torch.cat([V[:,o].float()*ee[o].abs().float()[None,:],w[t,:d,j,None]*.28],dim=1)
            kernels=kernels.T.reshape(-1,16,7,7)/mult;ts=F.unfold(kernels,3,stride=2).transpose(1,2).reshape(-1,144);rows.append((proj@(ts*sc).T).T)
        R=torch.cat(rows);C=R.T@R;ee,V=torch.linalg.eigh(C.double());out.append(V[:,-1].float());allparts.append(C/C.trace())
    ee,V=torch.linalg.eigh(torch.stack(allparts).sum(0).double());out+=list(V[:,-2:].float().T.unbind(0));return out

def layer(K,d):
    samples=[]
    for i in range(0,N,192): samples.append(patches(batch(i))[::4,::7].reshape(-1,pars[-1][0].shape[0]*9))
    z=torch.cat(samples);del samples
    m=z.mean(0);z-=m; sc=z.square().mean(0).sqrt().clamp_min(.001); z/=sc;D=len(m)
    e,v=torch.linalg.eigh((z.T@z/len(z)).double());e=e.float();v=v.float(); P=v[:,-d:]/(e[-d:]+.06).sqrt()/sc[:,None]; Pw=v/(e+.06).sqrt()/sc[:,None]; del z
    # Fit normalized first/second-order patch descriptors using disjoint image regions
    sz=16 if K==32 else 8;coord=torch.arange(sz,device='cuda')+.5;yy,xx=torch.meshgrid(coord,coord,indexing='ij');center=((xx>sz*.24)&(xx<sz*.76)&(yy>sz*.24)&(yy<sz*.76));mask=torch.stack([center,(~center)&(yy<sz/2),(~center)&(yy>=sz/2)]).reshape(3,-1).float();mask=mask/mask.sum(1,keepdim=True)
    ij=torch.triu_indices(d,d,device='cuda');r,c=ij;h=[]
    for flip in range(2):
      for i in range(0,N,192):
        u=(patches(batch(i,flip))-m)@P;u=u/(.35+.65*u.square().mean(-1,keepdim=True).clamp_min(1e-6).sqrt());a=mask@u;qa=[]
        for maskrow in mask:
            q=u.transpose(1,2)@(u*maskrow[:,None]);qa.append(q[:,r,c])
        h.append(torch.cat([a,torch.stack(qa,1)],-1).flatten(1).half())
    t=y.repeat(2,1);h=torch.cat(h)
    # Capture within-class layout/appearance variation as well as the ten class means.
    # Paired flip average of these descriptors supplies a stable image representation.
    nsub=2 if K==32 else 4
    subs=x.new_zeros((N,10*nsub),dtype=torch.float32)
    hh=h[:N,::6].float()+h[N:,::6].float();hh=(hh-hh.mean(0))/(hh.std(0)+.025)
    # Within-class modes in a Fisher coordinate system emphasize appearance variation
    # that matters to recognition, instead of high-variance illumination modes alone.
    labels=y.argmax(1);cent=torch.stack([hh[labels==j].mean(0) for j in range(10)]);Z=hh-cent[labels];cov=Z.T@Z/N;cov.diagonal().add_(.4);fac=torch.linalg.solve(cov,cent.T);style=hh@fac;style=style/(style.std(0).clamp_min(.0001));dcent=torch.stack([style[labels==j].mean(0) for j in range(10)]);dist=torch.cdist(dcent,dcent).square();aff=torch.exp(-dist/dist[dist>0].median());
    for j in range(10):
        idx=torch.where(y[:,j]>0)[0];zj=hh[idx];zj-=zj.mean(0);ee,V=torch.linalg.eigh((zj.T@zj).double());pc=zj@V[:,-4:].float();pc=pc/pc.std(0).clamp_min(1e-5);st=style[idx]-style[idx].mean(0);joint=torch.cat([pc*.53,st],dim=1);ee,V=torch.linalg.eigh((joint.T@joint).double());xy=joint@V[:,-2:].float();r0=xy[:,1]>xy[:,1].median();sub=r0.long()
        if nsub==4:
            for side in [r0,~r0]:sub[side]=sub[side]*2+(xy[side,0]>xy[side,0].median()).long()
        subs[idx,j*nsub+sub]=1
    tt=subs.repeat(2,1);tt-=tt.mean(0);w,_=ridge(h,tt,.32);del h
    w=w.reshape(3,-1,10*nsub);wl=w[:,:d];qmat=w.new_zeros(3,10*nsub,d,d);qmat[:,:,r,c]=w[:,d:].transpose(1,2)*.5;qmat=qmat+qmat.transpose(2,3).contiguous();
    def orient(vec,lin):return vec*torch.sign((lin*vec).sum()).clamp(min=-1,max=1)
    seeds=[]
    for j in range(10*nsub):
        Q=qmat[:,j].sum(0);eig,vv=torch.linalg.eigh(Q.double());ix=eig.abs().argmax();vj=orient(vv[:,ix].float(),torch.sign(eig[ix])*wl[:,:,j].sum(0));seeds.append(vj)
    nq=K
    if K==32:
        seeds+=broadparts(P,m,sc)
    else:
        for j in range(10):seeds.append(wl[:,:,j*nsub:(j+1)*nsub].sum((0,2)))
        Q=qmat.flatten(0,1);qnorm=Q.square().sum((1,2),keepdim=True).sqrt();Z=(Q/qnorm).reshape(-1,d);ev,E=torch.linalg.eigh((Z.T@Z).double());E=E.float()
        seeds+=list(E[:,-(nq-len(seeds)):].T.unbind(0));
    A=F.normalize(torch.stack(seeds,dim=1),dim=0)
    zz=[]
    for i in range(0,N,192*4):zz.append((patches(batch(i))[::3,::2].reshape(-1,D)-m)@P)
    zz=torch.cat(zz);proj=zz@A;ga=torch.quantile(proj,.63,dim=0);sds=proj.std(0); A=A/sds;ga=ga/sds
    # Conditional patch means within fixed halfspaces give a first-order descriptor of each image.
    h=[]
    for flip in range(2):
      for i in range(0,N,192):
        u=(patches(batch(i,flip))-m)@P;aa=u@A-ga;gates=(aa>0).float();extra=mask@F.relu(aa); count=mask@gates; hq=[]
        for maskrow in mask:
            raw=gates.transpose(1,2)@(u*maskrow[:,None]);res=raw-(raw*A.T).sum(-1,keepdim=True)*A.T/A.square().sum(0)[:,None];hq.append(res.flatten(1))
        h.append(torch.cat([torch.stack(hq,1),extra,count,mask@u],dim=2).flatten(1).half())
    h=torch.cat(h);lab=t.argmax(1);Fdim=h.shape[-1];ws=[]
    # A separate population covariance per binary contrast keeps common negative classes
    # from washing out the within-class part and texture statistics.
    for j in range(10):
        mass=.55+aff[lab,j]+1.7*(lab==j).float();wt=mass/mass.sum();mid=torch.zeros(Fdim,device='cuda');
        for i in range(0,len(h),3072):mid+=wt[i:i+3072]@h[i:i+3072].float()
        G=torch.zeros(Fdim,Fdim,device='cuda');rhs=torch.zeros(Fdim,1,device='cuda');
        for i in range(0,len(h),3072):
            sub=h[i:i+3072].float()-mid;ss=mass[i:i+3072].sqrt()[:,None];X=sub*ss;G.addmm_(X.T,X);rhs.addmm_(X.T,ss*t[i:i+3072,j,None])
        G.diagonal().add_(.45*G.diagonal().clamp_min(1e-8));ws.append(torch.cholesky_solve(rhs,torch.linalg.cholesky(G)));del G
    w=torch.cat(ws,1);del h
    w=w.reshape(3,-1,10);M=w[:,:nq*d].reshape(3,nq,d,10).permute(1,2,0,3).reshape(nq,d,-1)
    C=w[:,nq*d:nq*d+nq].permute(1,0,2).reshape(nq,30);occ=w[:,nq*d+nq:nq*d+2*nq].permute(1,0,2).reshape(nq,30);B=(M@C[:,:,None]).squeeze(-1).T
    B=B-(B*A).sum(0)/A.square().sum(0)*A;sdb=(zz@B).std(0).clamp_min(1e-8);B=B/sdb
    # The aligned constant part of each conditional descriptor supplies a bias correction.
    step=(.50*.85*(occ*C).sum(1)/sdb).clamp(-.4,.4);ga=ga-step
    # Each partition is represented by a single affine feature aligned to its regional score profile.
    ww=P@(A+.85*B);bias=-m@ww-ga;put(ww.T.reshape(K,-1,3,3),bias)

def head():
    f=[]
    for flip in range(2):
      for i in range(0,N,192):
        u=batch(i,flip);f.append(F.avg_pool2d(u,2).flatten(1))
    a=torch.cat(f).double();lab=y.argmax(1).repeat(2);mu=a.mean(0);std=a.std(0).clamp_min(1e-6);z=(a-mu)/std;z=torch.cat([z,torch.ones_like(z[:,:1])],1);d=z.shape[1];
    G=torch.stack([z[lab==j].T@z[lab==j]/(len(z)/10) for j in range(10)]); means=G[:,:,-1];within=(G-means[:,:,None]*means[:,None,:]).mean(0);within.diagonal().add_(.025);dm=means[:,None,:]-means[None,:,:];ds=(dm@torch.linalg.inv(within)*dm).sum(-1).clamp_min(0)
    # Class co-occurrence risk under a pooled Gaussian metric gives more weight to plausible confusions.
    prior=(ds/(-6)).exp()+.065;A=z.new_zeros(10,d,10,d);H=z.new_zeros(10,d)
    for c in range(10):
        for j in range(c):
            g=prior[c,j]*(G[c]+G[j]);v=prior[c,j]*dm[c,j];A[c,:,c,:]+=g;A[j,:,j,:]+=g;A[c,:,j,:]-=g;A[j,:,c,:]-=g;H[c]+=v;H[j]-=v
    A=A.reshape(10*d,10*d);A.diagonal().add_(.012);W=torch.linalg.solve(A,H.flatten()).reshape(10,d);ww=W[:,:-1]/std;state['fc.weight']=ww.float().cpu();state['fc.bias']=(W[:,-1]-ww@mu).float().cpu()
first();layer(32,56);layer(64,64);head();torch.save(state,'programmed.pt')
