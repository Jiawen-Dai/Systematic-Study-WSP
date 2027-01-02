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
    G.diagonal().add_(reg*G.diagonal().clamp_min(1e-8));return torch.cholesky_solve(h,torch.linalg.cholesky(G)),mu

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
    for j in range(10):
        idx=torch.where(y[:,j]>0)[0];zj=hh[idx];zj-=zj.mean(0);ee,V=torch.linalg.eigh((zj.T@zj).double());xy=zj@V[:,-2:].float();r0=xy[:,1]>xy[:,1].median();sub=r0.long()
        if nsub==4:
            for side in [r0,~r0]:sub[side]=sub[side]*2+(xy[side,0]>xy[side,0].median()).long()
        subs[idx,j*nsub+sub]=1
    tt=subs.repeat(2,1);tt-=tt.mean(0);w,_=ridge(h,tt,.4)
    # Local contrast teacher: emphasize class distinctions amongst its closest fitting centroids.
    means=torch.stack([hh[y[:,j]>0].mean(0) for j in range(10)]);Z=hh[:,::3];cov=(Z.T@Z/len(Z));cov.diagonal().add_(.18);proj=torch.linalg.solve(cov,means[:,::3].T);rep=Z@proj;R=torch.stack([rep[y[:,j]>0].mean(0) for j in range(10)]);dist=torch.cdist(R,R);lab=t.argmax(1)
    av=h.reshape(len(h),3,-1).mean(1,dtype=torch.float32).half();del h;local=[]
    for j in range(10):
        neigh=dist[j].argsort()[:5];keep=torch.isin(lab,neigh);L,_=ridge(av[keep],tt[keep,j*nsub:(j+1)*nsub],.7);local.append(L)
    LF=torch.cat(local,dim=1);del av
    w=w.reshape(3,-1,10*nsub);wl=w[:,:d];qmat=w.new_zeros(3,10*nsub,d,d);qmat[:,:,r,c]=w[:,d:].transpose(1,2)*.5;qmat=qmat+qmat.transpose(2,3).contiguous();
    def orient(vec,lin):return vec*torch.sign((lin*vec).sum()).clamp(min=-1,max=1)
    seeds=[]
    for j in range(10*nsub):
        Q=qmat[:,j].sum(0);QL=torch.zeros_like(Q);QL[r,c]=.5*LF[d:,j];QL=QL+QL.T.contiguous();Q=Q+.9*QL*Q.norm()/QL.norm().clamp_min(1e-8);eig,vv=torch.linalg.eigh(Q.double());ix=eig.abs().argmax();vj=orient(vv[:,ix].float(),torch.sign(eig[ix])*wl[:,:,j].sum(0));seeds.append(vj)
    nq=K
    if K==32:
        seeds+=broadparts(P,m,sc)
    else:
        for j in range(10):seeds.append(wl[:,:,j*nsub:(j+1)*nsub].sum((0,2)))
        Q=qmat.flatten(0,1);qnorm=Q.square().sum((1,2),keepdim=True).sqrt();Z=(Q/qnorm).reshape(-1,d);ev,E=torch.linalg.eigh((Z.T@Z).double());E=E.float()
        seeds+=list(E[:,-(nq-len(seeds)):].T.unbind(0));
    A=F.normalize(torch.stack(seeds,dim=1),dim=0)
    # Use a positive patch energy scale to set the threshold relative to texture strength.
    energy=(m.clamp_min(.04)).reciprocal()
    if K==32:energy[-27:]=0
    energy=energy/(m@energy);zz=[];power=[]
    for i in range(0,N,192*4):
        src=patches(batch(i))[::3,::2].reshape(-1,D);zz.append((src-m)@P);power.append(.55+.45*(src@energy))
    zz=torch.cat(zz);power=torch.cat(power);proj=zz@A;ga=torch.quantile(proj/power[:,None],.73,dim=0);sds=proj.std(0); A=A/sds;ga=ga/sds
    # Conditional patch means within fixed halfspaces give a first-order descriptor of each image.
    h=[]
    for flip in range(2):
      for i in range(0,N,192):
        src=patches(batch(i,flip));u=(src-m)@P;aa=u@A-(.55+.45*(src@energy))[:,:,None]*ga;gates=(aa>0).float();extra=mask@F.relu(aa); count=mask@gates; hq=[]
        for maskrow in mask:
            raw=gates.transpose(1,2)@(u*maskrow[:,None]);res=raw-(raw*A.T).sum(-1,keepdim=True)*A.T/A.square().sum(0)[:,None];hq.append(res.flatten(1))
        h.append(torch.cat([torch.stack(hq,1),extra,count,mask@u],dim=2).flatten(1).half())
    h=torch.cat(h);w,_=ridge(h,t,.45);del h
    w=w.reshape(3,-1,10);M=w[:,:nq*d].reshape(3,nq,d,10).permute(1,2,0,3).reshape(nq,d,-1)
    C=w[:,nq*d:nq*d+nq].permute(1,0,2).reshape(nq,30);B=(M@C[:,:,None]).squeeze(-1).T
    B=B-(B*A).sum(0)/A.square().sum(0)*A;B=B/(zz@B).std(0).clamp_min(1e-7)
    # Each partition is represented by a single affine feature aligned to its regional score profile.
    ww=P@(A+.85*B);bias=-m@ww-.55*ga;ww=ww-.45*energy[:,None]*ga;put(ww.T.reshape(K,-1,3,3),bias)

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
first();layer(32,72);layer(64,84);head();torch.save(state,'programmed.pt')
