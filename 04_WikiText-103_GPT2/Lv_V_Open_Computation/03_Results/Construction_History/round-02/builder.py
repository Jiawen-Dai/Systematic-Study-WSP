import numpy as np, scipy.sparse as sp
from inference import zero_body, save_body
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rng=np.random.default_rng(103); E=np.load('/data/wte.npy'); P=np.load('/data/wpe.npy'); t=np.load('/train/tokens.npy',mmap_mode='r'); V=len(E); I=np.eye(768); B=zero_body(); cl=np.array([36,496]); slot=np.array([i for i in range(192) if i not in cl]); ns=len(slot); keep=np.ones(768);keep[cl]=0; keep[slot]=0
C=sp.csr_matrix((V,V),dtype=np.float32)
for i in range(0,len(t)-1,4000000):
 a=t[i:min(i+4000000,len(t)-1)];C+=sp.coo_matrix((np.ones(len(a),np.float32),(a,t[i+1:i+1+len(a)])),shape=(V,V)).tocsr()
C.sort_indices(); n=np.asarray(C.sum(1))[:,0].astype(float); f=np.asarray(C.sum(0))[0].astype(float); p=(f+1)/(f+1).sum(); order=np.argsort(-n); w=p**.65;w/=w.sum(); w=.50*w+.32*p+.18/V; mu=w@E; X=np.column_stack((E-mu,np.ones(V))); G=X.T@(w[:,None]*X)+np.diag(np.r_[np.full(768,.00008),1e-9]);D=X@np.linalg.inv(G); coef=(w[:,None]*D).astype('f'); y=np.log(p); base=y@coef
# Cluster successor vocabulary into broad embedding classes; common tokens have their own classes.
A=(E-E.mean(0)); A/=np.linalg.norm(A,axis=1)[:,None]+1e-8; anch=rng.choice(order[180:],480,replace=False,p=(lambda x:x/x.sum())(p[order[180:]]**.55)); groups=np.argmax(A@A[anch].T,axis=1); groups[order[:180]]=480+np.arange(180); K=660; Gs=sp.csr_matrix((np.ones(V,'f'),(np.arange(V),groups)),shape=(V,K)); cg=(C@Gs).toarray(); pg=np.bincount(groups,weights=p,minlength=K)+1e-14; gc=Gs.T@coef; alpha=12+.045*n; bb=3.+.12*cg; lg=(np.log1p(cg/(alpha[:,None]*pg))-np.log1p(cg/bb)).astype('f'); H=lg@gc+base; J=np.zeros((V,20),'i'); val=np.zeros_like(J,dtype='f'); L=C.copy()
for i in range(V):
 sl=slice(C.indptr[i],C.indptr[i+1]); j=C.indices[sl]; c=C.data[sl]; leaf=np.log1p(c*pg[groups[j]]/(bb[i,groups[j]]*p[j])); L.data[sl]=leaf; k=min(len(c),J.shape[1]);
 if k:
  s=np.argpartition(c,-k)[-k:];J[i,:k]=j[s]; val[i,:k]=c[s]/(n[i]+15)
H+=L@coef
for i in range(0,V,128):
 sl=slice(i,i+128);j=J[sl]; xx=X[j]; dd=D[j];u=xx@dd.transpose(0,2,1);ii=np.arange(j.shape[1]);u[:,ii,ii]+=1/(.6*val[sl]+1e-10); ci=val[sl]*(n[sl,None]+15); g=groups[j];target=y[j]+np.take_along_axis(lg[sl],g,1)+np.log1p(ci*pg[g]/(np.take_along_axis(bb[sl],g,1)*p[j])); r=target-(xx@H[sl,:,None])[:,:,0]; H[sl]+=(dd.transpose(0,2,1)@np.linalg.solve(u,r[:,:,None]))[:,:,0]
H=H[:,:768].copy(); prior=base[:768].copy(); H-=prior; del cg,lg,bb,D,X,L
# discriminant directions and linear projections use weighted conditional means
wi=n/n.sum(); hm=wi@H; H-=hm; prior+=hm; root=np.linalg.cholesky(G[:768,:768]); HH=(H@root).astype('f'); cov=HH.T@(wi[:,None]*HH); ev,evc=np.linalg.eigh(cov); vec=evc[:,-ns:][:,::-1]; Z=HH@vec; dec=np.linalg.solve(root.T,vec).T; Zstd=np.maximum(np.sqrt(wi@(Z**2)),.08);Z/=Zstd;dec*=Zstd[:,None]
# Stabilize layer norms with equal opposite clamping; make token-only features invariant to position PCs.
Ec=E.astype(float)-E.mean(1,keepdims=True); em=wi@Ec; pos=P-P.mean(1,keepdims=True); SVD=np.linalg.svd(pos,full_matrices=False)[2][:36]; offset=-P.mean(0); offset[cl[0]]=256;offset[cl[1]]=-256; B['blocks.0.attn_out.bias']=offset; scale=256*(2/768)**.5; F=[]; gates=[]
for layer in range(2):
 mask=np.ones(768) if layer==0 else keep.copy();mask[cl]=0; aa=np.vstack((SVD, np.ones(768)))*mask; proj=np.diag(mask)-aa.T@np.linalg.pinv(aa@aa.T)@aa; ee=(Ec-em)@proj; cv=ee.T@(wi[:,None]*ee)+.0005*I; vi,vu=np.linalg.eigh(cv); white=(vu/vi**.5)@vu.T; ex=ee@white; idx=order[:370] if layer==0 else order[370:910]; W=(white@ex[idx].T)/(np.sum(ex[idx]**2,axis=1)+1e-8); thresh=np.full(len(idx),.63); W*=11; bias=-11*thresh; nlin=240 if layer==0 else 100
 # CCA-like supervised linear & thresholded directions
 R=ex.T@(wi[:,None]*HH); U,sv,_=np.linalg.svd(R,full_matrices=False); raw=white@U[:,:nlin]; W=np.column_stack((W,raw));bias=np.r_[bias,np.full(nlin,8.)]; rem=768-len(bias); ix=rng.choice(120,rem,replace=True); sign=rng.choice([-1.,1.],rem); W=np.column_stack((W,white@U[:,ix]*(sign*2)));bias=np.r_[bias,np.full(rem,-.8)]; W=proj@W; z=(Ec-em)@W+bias; feat=(z*.5*(1+np.tanh(np.sqrt(2/np.pi)*(z+.044715*z**3)))).astype('f'); F.append(feat); gates.append((W,bias-em@W));
ff=np.column_stack(F); fm=wi@ff; ff=(ff-fm).astype('f'); std=np.maximum(np.sqrt(wi@(ff**2)),.08);ff/=std;Gf=ff.T@(wi[:,None]*ff); pred=np.linalg.solve(Gf+.0015*np.eye(1536),ff.T@(wi[:,None]*Z));pred/=std[:,None];
for i in range(2):
 q=f'blocks.{i}.';B[q+'ln2.weight'][:]=scale; W,bias=gates[i];B[q+'mlp_in.weight']=W.T;B[q+'mlp_in.bias']=bias; sl=slice(i*768,(i+1)*768);B[q+'mlp_out.weight'][slot]=(.55*pred[sl]).T; B[q+'mlp_out.bias'][slot]=-.55*fm[sl]@pred[sl]
# Linear decode of the latent channels; eliminate the scratch residual input using an explicit first-layer linear correction in future revisions.
q='blocks.2.';B[q+'ln2.weight'][:]=scale; B[q+'mlp_in.weight'][:ns,slot]=np.eye(ns);B[q+'mlp_in.bias'][:ns]=6; D2=dec/.55; D2[:,cl]=0; D2-=D2.mean(1,keepdims=True);D2[:,cl]=0; B[q+'mlp_out.weight'][:,:ns]=D2.T*12; B[q+'mlp_out.bias'][:]=-6*D2.sum(0)*12; B[q+'mlp_out.bias'][cl]=[16384,-16384];B['ln_f.weight'][:]=16384*(2/768)**.5/12; B['ln_f.weight'][cl]=0;B['ln_f.bias']=prior;save_body(B,'body.f32')