import numpy as np, scipy.sparse as sp
from inference import zero_body,save_body
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rng=np.random.default_rng(314);E=np.load('/data/wte.npy');P=np.load('/data/wpe.npy');t=np.load('/train/tokens.npy',mmap_mode='r');V=len(E);d=768;I=np.eye(d); B=zero_body(); cl=np.array([766,767]);slot=np.arange(180);ts=np.arange(240,400);ls=np.arange(505,601); ns=len(slot);nt=len(ts);nl=len(ls);scale=1024*(2/d)**.5
C=sp.csr_matrix((V,V),dtype='f')
for i in range(0,len(t)-1,4000000):
 a=t[i:min(i+4000000,len(t)-1)]; C+=sp.coo_matrix((np.ones(len(a),'f'),(a,t[i+1:i+1+len(a)])),shape=(V,V)).tocsr()
n=np.asarray(C.sum(1))[:,0].astype(float); f=np.asarray(C.sum(0))[0].astype(float);p=(f+1)/(f+1).sum();wi=n/n.sum();order=np.argsort(-f); w=p**.65; w=.5*w/w.sum()+.32*p+.18/V; mu=w@E; X=np.column_stack((E-mu,np.ones(V)));G=X.T@(w[:,None]*X)+np.diag(np.r_[np.full(d,.00008),1e-9]);D=X@np.linalg.inv(G);coef=(w[:,None]*D).astype('f');y=np.log(p);base=y@coef;root=np.linalg.cholesky(G[:d,:d]);A=E-E.mean(0);A/=np.linalg.norm(A,axis=1)[:,None]+1e-8;ai=rng.choice(order[180:],512,replace=False,p=(lambda x:x/x.sum())(p[order[180:]]**.55)); groups=np.argmax(A@A[ai].T,axis=1);groups[order[:180]]=512+np.arange(180);K=692;Gs=sp.csr_matrix((np.ones(V,'f'),(np.arange(V),groups)),shape=(V,K));pg=np.bincount(groups,weights=p,minlength=K)+1e-14;gc=Gs.T@coef
def teacher(C,frac=.04,leafscale=.1,strength=.65,ref=None):
 C=C.tocsr();C.sort_indices();N=np.asarray(C.sum(1)).ravel().astype(float);cg=(C@Gs).toarray();alpha=10+frac*N;bb=3+leafscale*cg;r=(p[None,:] if ref is None else ref);ri=np.arange(len(N))%len(r);pg0=np.asarray(Gs.T@r.T).T+1e-15;lg=(np.log1p(cg/(alpha[:,None]*pg0[ri]))-np.log1p(cg/bb)).astype('f');b0=base if ref is None else base*0;H=lg@gc+b0;J=np.zeros((len(N),24),'i');val=np.zeros(J.shape,'f');L=C.copy()
 for i in range(len(N)):
  sl=slice(C.indptr[i],C.indptr[i+1]);j=C.indices[sl];c=C.data[sl];g=groups[j];L.data[sl]=np.log1p(c*pg0[ri[i],g]/(bb[i,g]*r[ri[i],j]));k=min(len(c),J.shape[1]);
  if k:
   s=np.argpartition(c,-k)[-k:];J[i,:k]=j[s];val[i,:k]=c[s]
 H+=L@coef
 for i in range(0,len(H),128):
  sl=slice(i,i+128);j=J[sl];xx=X[j];dd=D[j];u=xx@dd.transpose(0,2,1);ii=np.arange(j.shape[1]);ci=val[sl];u[:,ii,ii]+=(N[sl,None]+15)/(strength*ci+1e-9);g=groups[j];rr=ri[sl,None];yt=np.take_along_axis(lg[sl],g,1)+np.log1p(ci*pg0[rr,g]/(np.take_along_axis(bb[sl],g,1)*r[rr,j]));yt=yt+y[j] if ref is None else yt;res=yt-(xx@H[sl,:,None])[:,:,0];H[sl]+=(dd.transpose(0,2,1)@np.linalg.solve(u,res[:,:,None]))[:,:,0]
 return H[:,:768]-b0[:768]
H=teacher(C);hm=wi@H;H-=hm;prior=(base[:768]+hm)*.80;HH=(H@root).astype('f');eig,vec=np.linalg.eigh(HH.T@(wi[:,None]*HH));vec=vec[:,-ns:][:,::-1];Z=HH@vec;dec=np.linalg.solve(root.T,vec).T;zs=np.maximum(np.sqrt(wi@(Z**2)),.06);Z/=zs;dec*=zs[:,None];dec*=1.15
P0=P-P.mean(0); Ec=E.astype(float); em=wi@Ec; pcs=np.linalg.svd(P,full_matrices=False)[2][:40]; offset=-P.mean(0); offset[cl]=[1024,-1024]; B['blocks.0.attn_out.bias']=offset; allix=np.arange(d)
def clean(ix):
 u=np.column_stack((pcs[:,ix].T,np.ones(len(ix))));pp=np.zeros((d,len(ix)));pp[ix]=np.eye(len(ix))-u@np.linalg.pinv(u);return pp
def gel(z):return z*.5*(1+np.tanh(.79788456*(z+.044715*z**3)))
def invroot(m):
 e,u=np.linalg.eigh(m);return (u/np.maximum(e,1e-12)**.5)@u.T
def ridge(A,Y,pw,lam):
 M=pw@A;F=(A-M).astype('f');s=np.maximum(np.sqrt(pw@(F**2)),.03);F/=s;ym=pw@Y; R=np.linalg.solve(F.T@(pw[:,None]*F)+lam*np.eye(F.shape[1]),F.T@(pw[:,None]*(Y-ym)))/s[:,None];return R,ym-M@R
left=np.setdiff1d(allix,np.r_[slot,cl,ls]);free=np.setdiff1d(left,ts);Pfree=clean(free);N=np.zeros((d,ns));N[slot]=np.eye(ns);U=np.vstack((P0,8*np.ones(d)));N[free]=-np.linalg.solve(U[:,free].T@U[:,free]+.05*np.eye(len(free)),U[:,free].T@U[:,slot]); gain=1.3;Zt=Z-(Ec+offset)@N/gain;F=[]
for l in range(2):
 ix=np.setdiff1d(allix,cl) if l==0 else left; pr=clean(ix); ee=(Ec-em)@pr; wh=invroot(ee.T@(wi[:,None]*ee)+.0005*np.eye(len(ix))); ex=ee@wh;A0=pr@wh;ids=order[:370] if l==0 else order[370:850]; W=(A0@ex[ids].T)*11/(np.sum(ex[ids]**2,axis=1)+1e-8); bias=np.full(len(ids),-6.6);U,sv,_=np.linalg.svd(ex.T@(wi[:,None]*HH),full_matrices=False);k=100 if l==0 else 30;W=np.column_stack((W,A0@U[:,:k]));bias=np.r_[bias,np.full(k,6.)];rem=d-len(bias); ii=rng.choice(160,rem);W=np.column_stack((W,A0@U[:,ii]*rng.choice([-2.,2.],rem)));bias=np.r_[bias,np.full(rem,-.85)];F.append(gel((Ec-em)@W+bias).astype('f'));q='blocks.%d.'%l;B[q+'ln2.weight'][:]=scale;B[q+'mlp_in.weight']=W.T;B[q+'mlp_in.bias']=bias-(em+offset)@W
F.append(((Ec-em)@Pfree).astype('f'));R,bias=ridge(np.column_stack(F),Zt,wi,.0014);x1=(Ec+offset+P.mean(0)).copy();x2=x1.copy()
for l in range(2):
 q='blocks.%d.'%l;B[q+'mlp_out.weight'][slot]=gain*R[l*d:(l+1)*d].T;x2[:,slot]+=F[l]@B[q+'mlp_out.weight'][slot].T
 if l==0:x1=x2.copy()
N[free]+=gain*(Pfree@R[1536:])[free];readbias=bias-(em+offset)@Pfree@R[1536:];del F,HH
# Long prefix descriptor, predictive topic-word table, and analytic neural readout.
pr=clean(left);ew=(Ec-em)@pr;wh=invroot(ew.T@(wi[:,None]*ew)+.001*np.eye(len(left)));_,u0=np.linalg.eigh(ew.T@(wi[:,None]*ew));pp=pr@wh@u0[:,-320:];et=((Ec-em)@pp).astype('f');bs=64;step=2048;blocks=t[:len(t)//step*step].reshape(-1,step)[:,:1024].reshape(-1,bs);nb=len(blocks);ix0=np.tile(np.arange(16),nb//16)>=8;YY=sp.csr_matrix((np.ones(nb*bs,'f'),blocks.reshape(-1).astype('i'),np.arange(0,(nb+1)*bs,bs,dtype='i')),shape=(nb,V));YY.sum_duplicates();bm=(YY@et).reshape(-1,16,320)/bs;prefix=bm.cumsum(1)[:,:15,:]/np.arange(1,16,dtype='f')[None,:,None];ctx=prefix[:,7:,:].reshape(-1,320).copy();Yb=YY[ix0];del bm,YY,prefix;cm=ctx.mean(0);ctx-=cm;ev,u=np.linalg.eigh(ctx.T@ctx/len(ctx));L=u[:,-nt:]/np.sqrt(ev[-nt:]+.00015);T=(ctx@L).astype('f');Tmat=pp@L;toff=-(em+offset)@Tmat-cm@L;Ktop=3072;A=T[:,-80:].copy()*np.maximum(ev[-80:],1e-8)**.27;A/=np.sqrt((A**2).sum(1,keepdims=True)+1e-8);cent=A[rng.choice(len(T),Ktop,replace=False)];lab=np.concatenate([(A[k:k+2048]@cent.T).argmax(1) for k in range(0,len(T),2048)]);lc=np.bincount(lab,minlength=Ktop).astype(float);pool=sp.csr_matrix((np.ones(len(T),'f'),(lab,np.arange(len(T)))),shape=(Ktop,len(T)));hb=teacher((pool@Yb).tocsr(),.09,.18,.45);del Yb,A;pw=lc/lc.sum();ct=(pool@T)/np.maximum(lc[:,None],1);U,_,_=np.linalg.svd(ct.T@(pw[:,None]*(hb@root)),full_matrices=False);kk=120;dirs=U[:,rng.choice(75,kk)]*rng.choice([-1.,1.],kk);Wt=np.column_stack((np.eye(nt),dirs*1.3));bt=np.r_[np.full(nt,7.),np.full(kk,-.7)];ntf=len(bt);TF=np.zeros((Ktop,ntf));
for k in range(0,len(T),4096):
 z=gel(T[k:k+4096]@Wt+bt).astype('f');TF+=pool[:,k:k+len(z)]@z
TF/=np.maximum(lc[:,None],1);Rt,tbias=ridge(TF,hb,pw,.022);tg=1.07
# Positional skew score: estimate signed lag with exact token-covariance regularization. Suppress the diagonal using token identity.
ix=np.setdiff1d(allix,np.r_[slot,cl]);e=Ec[:,ix].copy();me=e.mean(0);e-=me;e-=e.mean(1,keepdims=True);po=P0[:1023,ix].astype(float);po-=po.mean(1,keepdims=True);dw,v=np.linalg.eigh(e.T@e/V+3e-7*np.eye(len(ix)));B0=v/np.sqrt(dw);u,s,vh=np.linalg.svd(po@B0,full_matrices=False);k=23;R=B0@vh[:k].T;R-=R.mean(0);z=po@R;sd=np.sqrt((z*z).mean(0));R/=sd;z=np.column_stack((z/sd,np.ones(len(z))));cv=np.diag(np.r_[1/sd**2,0]);i,j=np.triu_indices(k+1,1);gg=np.zeros((len(i),len(i)));h=np.zeros(len(i));ij=i*(k+1)+j;ji=j*(k+1)+i
for lag in np.unique(np.r_[1,2,3,4,np.arange(5,47,3),np.arange(48,1023,12)]):
 lo=max(0,488-lag);a=z[lo+lag:];b=z[lo:-lag];yy=a[:,i]*b[:,j]-a[:,j]*b[:,i];goal=32*np.tanh(lag/32)+.1*lag;wt=1/goal**2;ss=a.T@a+b.T@b+len(a)*cv;reg=np.kron(ss,cv)+np.kron(cv,ss);gg+=wt*(yy.T@yy+reg[ij[:,None],ij]-reg[ij[:,None],ji]);h-=wt*goal*yy.sum(0)
M=np.zeros_like(cv);M[i,j]=np.linalg.solve(gg+1e-6*np.eye(len(gg)),h);M-=M.T.copy();u,s,v=np.linalg.svd(M);ff=u*np.sqrt(s*8);fg=v.T*np.sqrt(s*8);AQ=np.zeros((d,64));AK=AQ.copy();AQ[ix,:24]=R@ff[:-1];AK[ix,:24]=R@fg[:-1];rp=rng.normal(size=(len(ix),40));vp=np.linalg.svd(po,full_matrices=False)[2][:30];rp-=vp.T@(vp@rp);rp-=rp.mean(0);aa=e@rp;dw,v=np.linalg.eigh(aa.T@aa/V);rp=(rp@v)*np.sqrt(72/(40*dw));AQ[ix,24:]=rp;AK[ix,24:]=-rp;bq=np.r_[ff[-1],np.zeros(40)]-me@AQ[ix];bk=np.r_[fg[-1],np.zeros(40)]-me@AK[ix]
# Learn lower-dimensional descriptions of predecessors from lag-two outcome counts.
SG=sp.csr_matrix((V,K),dtype='f');
for k in range(0,len(t)-2,3000000):
 a=t[k:min(k+3000000,len(t)-2)];j=groups[t[k+2:k+2+len(a)]];SG+=sp.coo_matrix((np.ones(len(a),'f'),(a,j)),shape=SG.shape).tocsr()
spred=np.sqrt((SG.toarray()+50*pg)/(n[:,None]+50));ixv=np.setdiff1d(allix,cl);pv=clean(ixv);mx=wi@x1;ee=(x1-mx)@pv;wr=invroot(ee.T@(wi[:,None]*ee)+.0008*np.eye(len(ixv)));ex=ee@wr;UU,_,_=np.linalg.svd(ex.T@(wi[:,None]*spred),full_matrices=False);Av=pv@wr@UU[:,:nl];bv=-mx@Av;vt=(x1@Av+bv).astype('f');q='blocks.1.';B[q+'ln1.weight'][:]=scale
for hd in range((nl+63)//64):
 sl=slice(hd*64,(hd+1)*64);kl=slice(d+hd*64,d+(hd+1)*64);B[q+'qkv.weight'][sl]=AQ.T;B[q+'qkv.bias'][sl]=bq;B[q+'qkv.weight'][kl]=AK.T;B[q+'qkv.bias'][kl]=bk
B[q+'qkv.weight'][2*d:2*d+nl]=Av.T;B[q+'qkv.bias'][2*d:2*d+nl]=bv;lgain=3.;B[q+'attn_out.weight'][ls,:nl]=lgain*np.eye(nl)
# Class-smoothed trigram table conditioned on predecessor and current class. Singleton classes preserve common function words.
def partition(U,nanchor,nsolo):
 U=U.copy();U/=np.linalg.norm(U,axis=1)[:,None]+1e-9;a=rng.choice(order[nsolo:],nanchor,replace=False,p=(lambda x:x/x.sum())(wi[order[nsolo:]]**.65));g=np.argmax(U@U[a].T,axis=1);g[order[:nsolo]]=nanchor+np.arange(nsolo);return g
cc=partition(Z[:,:48]*np.sqrt(zs[:48]),160,56);pc=partition(vt[:,:64]*np.exp(-np.arange(64)/75.),192,56);nc=int(cc.max()+1);npre=int(pc.max()+1);cp=sp.csr_matrix((nc*npre,V),dtype='f');
for k in range(0,len(t)-2,3500000):
 a=t[k:min(k+3500000,len(t)-2)];ci=pc[a]*nc+cc[t[k+1:k+len(a)+1]];cp+=sp.coo_matrix((np.ones(len(a),'f'),(ci,t[k+2:k+len(a)+2])),shape=cp.shape).tocsr()
basec=(sp.csr_matrix((np.ones(V,'f'),(cc,np.arange(V))),shape=(nc,V))@C).toarray();nf=basec.sum(1,keepdims=True);rprior=(basec+(35+.003*nf)*p)/(nf*1.003+35);dh=teacher(cp,.09,.17,.62,rprior);fq=np.ravel(cp.sum(1)).astype(float);fq/=fq.sum();dh-=fq@dh;zz=(dh@root).astype('f');ev,uv=np.linalg.eigh(zz.T@(fq[:,None]*zz));uv=uv[:,-150:][:,::-1];dz=(zz@uv).astype('f');ddec=np.linalg.solve(root.T,uv).T
# Estimate the local feature moments, including the positional mixture, on a fixed sparse sample of training positions.
cu=36;cur=((x2@N/gain+readbias)[:,:cu]).astype('f');sel=np.arange(1037,len(t)-2,263);ids=t[sel];offs=np.arange(32);Pq=(P0@AQ).astype('f');Pk=(P0@AK).astype('f');eq=(Ec@AQ+bq).astype('f');ek=(Ec@AK+bk).astype('f');AL=np.zeros((len(ids),nl),'f');
def bf(x):
 x=np.ascontiguousarray(x,dtype='f');i=x.view('uint32');return ((i+32767+((i>>16)&1))&np.uint32(0xffff0000)).view('f')
for k in range(0,len(sel),1024):
 si=sel[k:k+1024];pos=si%512+512;j=t[si[:,None]-offs];qq=bf(eq[t[si]]+Pq[pos]);ke=bf(ek[j]+Pk[pos[:,None]-offs]);score=np.einsum('bh,bth->bt',qq,ke)/8;score=np.exp(score-score.max(1,keepdims=True));al=score/score.sum(1,keepdims=True);AL[k:k+len(si)]=np.einsum('bt,bth->bh',al,vt[j])+(x2[t[si]][:,ls]+P0[pos][:,ls])/lgain
C0=cur[ids];muC=C0.mean(0);muL=AL.mean(0);C0-=muC;AL-=muL;wc=invroot(C0.T@C0/len(ids)+.035*np.eye(cu));wl=invroot(AL.T@AL/len(ids)+.055*np.eye(nl));C0=(C0@wc).astype('f');AL=(AL@wl).astype('f');tar=(dz[pc[t[sel-1]]*nc+cc[ids]]+.31*dz[pc[t[sel-2]]*nc+cc[ids]]+.15*dz[pc[t[sel-3]]*nc+cc[ids]]).astype('f');nf0=ns+ntf;rem=d-nf0;npair=(rem-nl)//2;Cw=np.zeros((cu,rem));Lw=np.zeros((nl,rem));Lb=np.zeros(rem);Lw[:,:nl]=np.eye(nl);Lb[:nl]=6.;sub=np.arange(0,len(ids),3);aa=AL[sub];bb=C0[sub];di=nl
for k in range((npair+1)//2):
 v,u,uh=None,None,None;v,s,uh=np.linalg.svd(bb.T@(aa*tar[sub,k,None]),full_matrices=False)
 for z in range(2):
  if di+1>=rem:break
  Cw[:,di:di+2]=v[:,z,None];Lw[:,di:di+2]=uh[z,:,None]*np.array([[1.,-1.]]);di+=2
fl=gel(C0@Cw+AL@Lw+Lb).astype('f');rl,bl=ridge(fl,tar,np.full(len(tar),1/len(tar)),.014);rl=rl@ddec;bl=bl@ddec;Wl=(N[:,:cu]/gain)@wc@Cw;Wl[ls]+=(wl@Lw)/lgain;lb=(readbias[:cu]-muC)@wc@Cw-muL@wl@Lw+Lb;dg=1.0
q='blocks.2.';B[q+'ln1.weight'][:]=scale; B[q+'qkv.weight'][1536:1536+nt]=Tmat.T; B[q+'qkv.bias'][1536:1536+nt]=toff;B[q+'attn_out.weight'][ts,:nt]=4*np.eye(nt);B[q+'ln2.weight'][:]=scale;B[q+'mlp_in.weight'][:ns]=N.T/gain;B[q+'mlp_in.bias'][:ns]=6+readbias;B[q+'mlp_in.weight'][ns:nf0,ts]=Wt.T/4;B[q+'mlp_in.bias'][ns:nf0]=bt;B[q+'mlp_in.weight'][nf0:]=Wl.T;B[q+'mlp_in.bias'][nf0:]=lb;read=np.vstack((dec,Rt*tg,rl*dg));oc=-6*dec.sum(0)+tbias*tg+bl*dg
fin=18.;read[:,cl]=0;read-=read.mean(1,keepdims=True);oc[cl]=0;oc-=oc.mean();B[q+'mlp_out.weight']=fin*read.T;B[q+'mlp_out.bias']=fin*oc;B[q+'mlp_out.bias'][cl]=[32768,-32768];B['ln_f.weight'][:]=32768*(2/d)**.5/fin;B['ln_f.weight'][cl]=0;B['ln_f.bias']=prior;save_body(B,'body.f32')