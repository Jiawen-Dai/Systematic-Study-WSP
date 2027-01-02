import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch, numpy as np, math, gc
from inference import Cifar10ViT,position_encoding
from torch.nn import functional as F
torch.set_grad_enabled(False); torch.manual_seed(471); torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
dev='cuda'
m=Cifar10ViT().to(dev); m.load_state_dict(torch.load('init_zero.pt',weights_only=True)); m.eval()
I=lambda d:torch.eye(d,device=dev,dtype=torch.float64)
def cov(x):
 x=x.reshape(-1,x.shape[-1]).double();return x.T@x/len(x)
def whiten(x,reg=.02):
 xs=x[:1800].reshape(-1,x.shape[-1]).double(); mu=xs.mean(0); G=cov(xs-mu); e,v=torch.linalg.eigh(G); W=(v*(e.clamp_min(0)+reg*e.mean()+1e-9).rsqrt())@v.T;return mu.float(), W.float()
def ridge(x,y,reg):
 x=x.double();y=y.double(); mx=x.mean(0);my=y.mean(0);x=x-mx
 g=x.T@x/len(x); w=torch.linalg.solve(g+I(len(g))*(g.diag().mean()*reg+1e-12), x.T@(y-my)/len(x));return w.float(),(my-mx@w).float()
def batches(fn,x,bs=384):return torch.cat([fn(t) for t in x.split(bs)],0)
raw=torch.as_tensor(np.load('/data/train_images.npy'),device=dev);label=torch.as_tensor(np.load('/data/train_labels.npy').reshape(-1),device=dev).long(); Y=F.one_hot(label,10).float(); N=len(Y)
# Dense fitting targets from a multiscale convolutional patch dictionary.
def kernel_targets(raw):
 rng=torch.Generator(device=dev).manual_seed(83619)
 def whitp(t,k,reg):
  t=t.reshape(-1,t.shape[-1]).double();mu=t.mean(0);e,v=torch.linalg.eigh(cov(t-mu));return mu.float(),(v[:,-k:]*(e[-k:]+e.mean()*reg).rsqrt()).float()
 def rgbp(t):
  t=t.float()/127.5-1;t=F.pad(t,(2,2,2,2),mode='reflect');return F.unfold(t,6,stride=2).transpose(1,2)
 t=rgbp(raw[:450]);mu,W=whitp(t,70,.035);u=(t-mu)@W;u=F.normalize(u.reshape(-1,70),dim=1);K=u[torch.randperm(len(u),generator=rng,device=dev)[:960]].T.contiguous();r,c=torch.meshgrid(torch.arange(8,device=dev),torch.arange(8,device=dev),indexing='ij');ms=torch.stack([torch.ones_like(r),r<3,r>=5,((r-3.5)**2+(c-3.5)**2)<9,(c<2)|(c>=6)]).float().reshape(-1,64);ms=ms/ms.sum(1,keepdim=True)
 def fe0(t):
  v=(rgbp(t)-mu)@W;dots=(v/(v.square().sum(2,keepdim=True)+9).sqrt())@K;f=(dots-.16).clamp_min(0);return F.avg_pool2d(f.transpose(1,2).reshape(-1,K.shape[1],16,16),2).flatten(2).transpose(1,2)
 f0=batches(lambda t:fe0(t).half(),raw,96);mu2,W2=whitp(f0[:800].float(),72,.2); base=batches(lambda f:(f.float()-mu2)@W2,f0)
 def wp(t):return F.unfold(F.pad(t.transpose(1,2).reshape(-1,72,8,8),(1,1,1,1),mode='replicate'),3).transpose(1,2)
 t=wp(base[:800]);mu3,W3=whitp(t,136,.65);vv=F.normalize(((t-mu3)@W3).reshape(-1,136),dim=1);K2=vv[torch.randperm(len(vv),device=dev,generator=rng)[:1920]].T.contiguous();
 def fe1(t):
  v=(wp(t)-mu3)@W3;dots=v/(v.square().sum(2,keepdim=True)+25).sqrt()@K2;return (dots-.095).clamp_min(0)
 f1=batches(lambda t:fe1(t).half(),base,128);del base
 ts=[];yp=[]
 for f in [f0,f1]:
  rf=batches(lambda t:(ms@t.float()).flatten(1),f,192); sd=rf.std(0).clamp_min(.003);co,bi=ridge(rf/sd,Y,.55);co/=sd[:,None];yp.append(rf@co+bi);co=co.reshape(len(ms),f.shape[-1],10).transpose(0,1).reshape(f.shape[-1],-1);mu4=f[:1000].float().mean((0,1));td=batches(lambda t:(t.float()-mu4)@co,f,256); tm,tw=whiten(td,.075);ts.append((td-tm)@tw)
 return ts, .25*yp[0]+.75*yp[1]
ts,soft=kernel_targets(raw)
# Mirror-paired appearances use the same class target and reflected token evidence.
raw=torch.stack([raw,raw.flip(-1)],1).flatten(0,1); Y=Y.repeat_interleave(2,0);soft=soft.repeat_interleave(2,0);label=label.repeat_interleave(2,0);ts=[torch.stack([f,f.reshape(-1,8,8,f.shape[-1]).flip(2).reshape_as(f)],1).flatten(0,1) for f in ts];N=len(Y)
# Smooth subclass coordinates describe variation in the local reference evidence within each true class.
regions=torch.stack([ts[1].mean(1),ts[1].reshape(N,8,8,-1)[:,:3].mean((1,2)),ts[1].reshape(N,8,8,-1)[:,2:6,2:6].mean((1,2))],1).reshape(N,-1);sub=torch.zeros((N,10,3),device=dev)
for j in range(10):
 a=regions[label==j];e,v=torch.linalg.eigh(cov(a-a.mean(0)));coords=(a-a.mean(0))@v[:,-3:].float();sub[label==j,j]=torch.tanh(coords/coords.std(0));
task=torch.cat([.4*Y+.6*soft,.67*sub.reshape(N,-1)],1)
p=position_encoding()[0].to(dev).double(); pc=p-p.mean(1,keepdim=True); p0=pc-pc.mean(0)
coord=torch.arange(8,device=dev,dtype=torch.float64)*10**(-.5);ax=torch.stack((coord.cos(),coord.sin()),1);targ=torch.cat([ax[:,None].expand(8,8,2),ax[None].expand(8,8,2)],-1).reshape(64,4);D=torch.linalg.solve(p0.T@p0+I(32)*2e-5,p0.T@(targ-targ.mean(0))); Q=torch.linalg.qr(torch.cat([torch.ones((32,1),device=dev,dtype=p.dtype),D],1),mode='complete')[0];A=Q[:,5]; U=Q[:,6:]; Pbias=-pc.mean(0)+A*6.5;d0=16
# Establish initial color and patch detail axes from fitting patch covariance.
def patches(t):return F.unfold(t.float()/127.5-1,(4,4),stride=4).transpose(1,2)
t=patches(raw[:2200]).reshape(-1,48).double(); mu=t.mean(0);e,v=torch.linalg.eigh(cov(t-mu));W=(v[:,-d0:].flip(1)*(e[-d0:].flip(0)+.014).rsqrt())*1.5
m.patch.weight.copy_((U[:,:d0]@W.T).reshape(32,3,4,4));m.patch.bias.copy_(Pbias-U[:,:d0]@(mu@W)); x=batches(lambda t:m.patch(t.float()/127.5-1).flatten(2).transpose(1,2)+m.positions,raw);del raw,t
# Decode the first harmonic independently of token contrast. Dot products subtract two at the matched key.
const=A/6.5; dc=(D+const[:,None]*targ.mean(0)).float(); const=const.float();U=U.float();A=A.float()
# Image-level ridge quadratic score matrices in standardized local coordinates.
def qfit(z,reg=.055):
 d=z.shape[-1]; ij=torch.triu_indices(d,d,device=dev); f=batches(lambda t:torch.cat([t.mean(1),(t.transpose(1,2)@t/64)[:,ij[0],ij[1]]],1),z)
 B,b=ridge(f,.63*soft[:len(f)]+.37*Y[:len(f)],reg); M=torch.zeros((10,d,d),device=dev);M[:,ij[0],ij[1]]=B[d:].T;M=(M+M.transpose(1,2))*.5
 return B[:d],M
# All class-pair weights and contrasts are set directly from the fitting statistics.
Cpair=(Y.T@soft)/(N/10);Cpair=Cpair+Cpair.T;Cpair.fill_diagonal_(-1);nearest=Cpair.argsort(descending=True,dim=1)[:,:2]
def mirror_precision(f,scale):
 pair=f.reshape(len(f)//2,2,-1);mn=pair.mean(1,keepdim=True);return (mn+scale*(pair-mn)).reshape_as(f)
def competing_axes(zw,M):
 d=zw.shape[-1];ij=torch.triu_indices(d,d,device=dev);f=batches(lambda t:torch.cat([t.mean(1),(t.transpose(1,2)@t/64)[:,ij[0],ij[1]]],1),zw); f=mirror_precision(f,1.3); dirs=[]
 # Class-vs-neighbor energy fits, restricting the statistics to the part of label space where a boundary matters.
 for j in range(10):
  ev,V=torch.linalg.eigh(M[j].double());dirs.append(V[:,ev.abs().argsort(descending=True)[:2]].float())
  jj=nearest[j]; yy=label[:len(f)];sel=(yy==j)|(yy==jj[0])|(yy==jj[1]); y0=(yy[sel]==j).float()*.62+soft[:len(f)][sel,j]*.38;w,_=ridge(f[sel],y0[:,None],.18);A=torch.zeros((d,d),device=dev);A[ij[0],ij[1]]=w[d:,0];A=(A+A.T)*.5;ev,V=torch.linalg.eigh(A.double());dirs.append(V[:,ev.abs().argsort(descending=True)[:3]].float())
 MM=M.transpose(0,1).reshape(d,-1);ev,V=torch.linalg.eigh((MM@MM.T).double());dirs.append(V[:,-6:].float());return torch.cat(dirs,1)
def margin_readout(f):
 # Pairwise probability-difference regression. Each pair's normal matrix uses its own weighted feature covariance.
 N,d=f.shape;mu=f.mean(0);F0=mirror_precision(f-mu,1.45).double();F0=torch.cat([F0,torch.ones((N,1),device=dev,dtype=torch.float64)],1);d+=1;Gr=F0.T@F0/N;tp=(soft.clamp_min(0)+.015);tp=tp/tp.sum(1,keepdim=True);t=.57*Y+.43*tp;tc=[F0.T@(F0*t[:,j:j+1])/N for j in range(10)];tc=torch.stack(tc);rhs=(F0.T@t.double()/N).T;MM=torch.zeros((10,d,10,d),device=dev,dtype=torch.float64);b=torch.zeros((10,d),device=dev,dtype=torch.float64)
 for j in range(10):
  for k in range(j):
   a=.65+3.0*Cpair[j,k].clamp_min(0);mt=a*(tc[j]+tc[k]+.12*Gr);vv=a*(rhs[j]-rhs[k]);MM[j,:,j,:]+=mt;MM[k,:,k,:]+=mt;MM[j,:,k,:]-=mt;MM[k,:,j,:]-=mt;b[j]+=vv;b[k]-=vv
 mat=MM.reshape(10*d,10*d);sol=torch.linalg.solve(mat+I(len(mat))*mat.diag().mean()*.017,b.flatten()).reshape(10,d).T;w=sol[:-1].float();return w,(sol[-1].float()-mu@w)
def gate_axes(zw):
 n=42000;z=zw[:n];d=z.shape[-1];i,j=torch.triu_indices(d,d,device=dev);r,c=torch.meshgrid(torch.arange(8,device=dev),torch.arange(8,device=dev),indexing='ij');ms=torch.stack([torch.ones_like(r),r<3,r>=5,((r-3.5)**2+(c-3.5)**2)<9]).float().reshape(-1,64);ms/=ms.sum(1,keepdim=True)
 def gram(t):
  grams=torch.stack([(t.transpose(1,2)@(t*mask[None,:,None]))[:,i,j] for mask in ms],1);return torch.cat([ms@t,grams],2).flatten(1)
 f=batches(gram,z);R,_=ridge(f,task[:len(f)],.19);k=task.shape[-1];R=R.reshape(4,-1,k)[:,d:].transpose(1,2).reshape(-1,len(i));M=torch.zeros((len(R),d,d),device=dev);M[:,i,j]=R;M=(M+M.transpose(1,2))*.5;D,S,V=torch.linalg.svd(M.flatten(1).double(),full_matrices=False);rot=(V[:12]*S[:12,None]).reshape(-1,d,d);go=[]
 for k,mt in enumerate(rot):
  ev,ve=torch.linalg.eigh(mt);go.append(ve[:,ev.abs().argsort(descending=True)[:(3 if k<4 else 2)]].float())
 return torch.cat(go,1)
def gated_dict(zw,M,l):
 # Use paired GELUs to carry two signals: response to a template, and a signed value in its active region.
 d=zw.shape[-1];ev,V=torch.linalg.eigh(cov(M.reshape(10,-1).T));rot=(V.flip(1).T.float()@M.reshape(10,-1)).reshape(10,d,d);gd=[]
 for j,mt in enumerate(rot[:9]):
  e,v=torch.linalg.eigh(mt.double());gd.append(v[:,e.abs().argsort(descending=True)[:(4 if j==0 else 3)]].float())
 u=gate_axes(zw);r,c=torch.meshgrid(torch.arange(8,device=dev),torch.arange(8,device=dev),indexing='ij');ms=torch.stack([torch.ones_like(r),r<3,r>=5,((r-3.5)**2+(c-3.5)**2)<9]).float().reshape(-1,64);ms=ms/ms.sum(1,keepdim=True)
 def feat(z):
  a=(z@u-.30)*2;g=torch.sigmoid(a*1.6);return torch.cat([z,F.gelu(a),(g[:,:,:,None]*z[:,:,None,:]).flatten(2)],2)
 reg=batches(lambda t:(ms@feat(t)).flatten(1),zw[:46000],64);m0=reg.shape[1]//4;sd=reg.std(0).clamp_min(.025);R,_=ridge(reg/sd,.45*Y[:len(reg)]+.55*soft[:len(reg)],.2);coef=(R/sd[:,None]).reshape(4,m0,10)[:,d+28:].reshape(4,28,d,10).permute(1,2,0,3).reshape(28,d,40)
 # Independently fit local foreground/background reference evidence in the same gated coordinates.
 hf=feat(zw[:1150]).reshape(-1,m0);T=ts[l][:1150].reshape(len(hf),-1);R,_=ridge(hf,T,.14);clocal=R[d+28:].reshape(28,d,-1);C=torch.cat([coef/coef.norm(),clocal/clocal.norm()*.8],2);left=torch.linalg.svd(C.double(),full_matrices=False)[0][:,:,0].T.float();left=left-u*(left*u).sum(0);left=F.normalize(left,dim=0);w=torch.cat([u+left*.49,u-left*.49],1);return w
for l,blk in enumerate(m.blocks):
 blk.norm1.weight.fill_(1);blk.norm2.weight.fill_(1); z=batches(blk.norm1,x);offs=([(-1,-1),(-1,1),(1,-1),(1,1)] if l==0 else [(0,-1),(0,1),(-1,0),(1,0)]); relative=1 if l==0 else 1.45; strength=12 if l==0 else 8.
 if l==2:
  Vfinal=torch.cat((U,Q[:,1:5].float()),1)
  # Four spatial regions: top, lower field, center, and lateral surroundings.
  pooled=[]
  C=dc[:,0]*math.cos(3.5*10**(-.5))+dc[:,1]*math.sin(3.5*10**(-.5)); E=dc[:,2]*math.cos(3.5*10**(-.5))+dc[:,3]*math.sin(3.5*10**(-.5))
  for h,(cy,wy,wx) in enumerate([(0,4,.6),(7,4,1.),(3.5,6.,6.),(3.5,1.,-4.)]):
   cy*=10**(-.5); rd=dc[:,0]*math.cos(cy)+dc[:,1]*math.sin(cy); kd=2.55*(wy*(rd-const)+wx*(E-const));blk.qkv.bias[8*h]=8**.5;blk.qkv.weight[32+8*h].copy_(kd)
   pooled.append(batches(lambda t:(((t@kd).softmax(1)[:,None,:]@t)[:,0]),z))
  pool=torch.stack(pooled,1);Pc=[]; bWs=[];bms=[]
  for h in range(4):
   ph=pool[:,h];pm,pw=whiten(ph,.015);Pc.append((ph-pm)@pw);bWs.append(pw);bms.append(pm)
  R,b=ridge(mirror_precision(torch.cat(Pc,1),1.3),task,.055); gg=[]
  for h in range(4):
   mat=R[h*32:h*32+32];vec=torch.linalg.svd(mat.double(),full_matrices=False)[0][:,:8].float(); W=bWs[h]@vec;blk.qkv.weight[64+8*h:72+8*h].copy_(W.T);blk.qkv.bias[64+8*h:72+8*h].copy_(-bms[h]@W);gg.append(Pc[h]@vec)
  g=torch.cat(gg,1);gm,gw=whiten(g,.013);gn=(g-gm)@gw; R,b=ridge(gn,Y,.04);B1=torch.linalg.svd(R.double(),full_matrices=True)[0].float();G=cov(gn@B1[:,9:]);v=torch.linalg.eigh(G)[1][:,-5:].float();T=gw@torch.cat((B1[:,:9],B1[:,9:]@v),1); W=T*4.; V=Vfinal[:,16:];blk.proj.weight.copy_(V@W.T);blk.proj.bias.copy_(-V@(gm@W));x=x+blk.proj(g)[:,None];del z
 else:
  for h,(dr,dc0) in enumerate(offs):
   rr=torch.zeros((4,4),device=dev)
   for j,off in [(0,dr),(2,dc0)]:
    a=off*relative*10**(-.5);rr[j:j+2,j:j+2]=torch.tensor([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]],device=dev)
   q=blk.qkv.weight[h*8:h*8+8]; k=blk.qkv.weight[32+h*8:32+h*8+8];sc=(strength*8**.5)**.5*(1.85 if l==0 else 2.2);q[:4].copy_(rr@dc.T*sc);k[:4].copy_(dc.T*sc);q[4].copy_(const*sc);k[4].copy_(-2*const*sc)
   blk.qkv.weight[64+8*h:72+8*h].copy_(U[:,:8].T)
  # Value subspaces reflect this particular offset, including spatial contrasts.
  n=1700;t=z[:n]; q,k,_=blk.qkv(t).reshape(n,64,3,4,8).permute(2,0,3,1,4).unbind(0);att=(q@k.transpose(-1,-2)/8**.5).softmax(-1);pre=att@t[:,None]; orig=t@U;oc,ow=whiten(orig,.045);oz=((orig-oc)@ow).reshape(-1,26); tg=ts[l][:n].reshape(len(oz),-1);out=torch.linalg.eigh(cov(tg))[1][:,-18:].float();tar=tg@out
  for j in range(4):
   gh=pre[:,j];gm,gw=whiten(gh,.055);zz=((gh-gm)@gw).reshape(len(oz),-1);rr,bb=ridge(oz,zz,.15);diff=zz-oz@rr-bb;cross=diff.T@tar/len(oz);S1=cross@cross.T;S2=S1*0
   for ww in tar.T:
    cross=diff.T@(ww[:,None]*oz)/len(oz);S2+=cross@cross.T
   ev,axes=torch.linalg.eigh((S1/S1.trace()+S2/S2.trace()).double());W=gw@axes[:,-8:].flip(1).float();blk.qkv.weight[64+8*j:72+8*j].copy_(W.T);blk.qkv.bias[64+8*j:72+8*j].copy_(-gm@W)
  def mix(t):
   packed=blk.qkv(t).reshape(len(t),64,3,4,8);q,k,v=packed.permute(2,0,3,1,4).unbind(0);return (((q@k.transpose(-1,-2)/8**.5).softmax(-1)@v).transpose(1,2)).reshape(-1,64,32)
  g=batches(mix,z); mg,Wg=whiten(g,.04); orig=z[:,:,:]@U[:,:d0];mo,Wo=whiten(orig); num=34000
  zz=torch.cat([(orig[:num]-mo)@Wo,(g[:num]-mg)@Wg],2);B,M=qfit(zz,.12);del zz,orig
  J=M[:,d0:,:].transpose(0,1).reshape(32,-1); H=J@J.T+.025*(B[d0:]@B[d0:].T);e,v=torch.linalg.eigh(H.double());W=(Wg@v[:,-(26-d0):].flip(1).float())*(1.6 if l==0 else 1.9);V=U[:,d0:];blk.proj.weight.copy_(V@W.T);blk.proj.bias.copy_(-V@(mg@W));x=x+batches(blk.proj,g); del g,z;torch.cuda.empty_cache()
 z=batches(blk.norm2,x);mu,W=whiten(z,.035); num=52000;zw=(z[:num]-mu)@W;B,M=qfit(zw,.065);
 # Five supervised quadratic axes per class; six broad non-class-specific axes.
 dirs=[]
 for mat in M:
  ev,vec=torch.linalg.eigh(mat.double());dirs.append(vec[:,ev.abs().argsort(descending=True)[:5]].float())
 J=M.transpose(0,1).reshape(32,-1);ev,vec=torch.linalg.eigh((J@J.T).double()); dirs.append(vec[:,-6:].float()); T=torch.cat(dirs,1)
 if l<2:T=gated_dict(zw,M,l)
 else:T=competing_axes(zw,M)
 del zw
 Fm=W@T*2.; fb=-mu@Fm-.6
 blk.fc1.weight.copy_(Fm.T);blk.fc1.bias.copy_(fb);h=batches(lambda a:F.gelu(blk.fc1(a)),z);del z
 if l<2:
  # Joint compression: allow original appearance features to contribute to target channels alongside nonlinear texture.
  r,c=torch.meshgrid(torch.arange(8,device=dev),torch.arange(8,device=dev),indexing='ij'); masks=torch.stack([torch.ones_like(r),r<3,r>=5, ((r-3.5)**2+(c-3.5)**2)<10]).float().reshape(4,64);masks/=masks.sum(1,keepdim=True)
  both=torch.cat([x@U,h],2);hm,hw=whiten(both,.023);rf=batches(lambda t:(masks@((t-hm)@hw)).flatten(1),both);co,_=ridge(mirror_precision(rf,1.3),task,.085);J=co.reshape(4,82,-1).transpose(0,1).reshape(82,-1);ht=((both[:4000]-hm)@hw).reshape(-1,82); tg=ts[l][:4000].reshape(len(ht),-1);Mc=ht.T@tg/len(ht);S1=J@J.T; S2=Mc@Mc.T;ev,v=torch.linalg.eigh((S1/S1.trace()+1.1*S2/S2.trace()).double());sz=16 if l==0 else 26;T=hw@v[:,-sz:].flip(1).float();T=T/(((both[:1200]-hm)@T).std((0,1)).clamp_min(.3))*1.7
  xp=x[:1800].reshape(-1,32)@U;hp=h[:1800].reshape(-1,56); lin=T[:26]@U[:,:sz].T-U.T;B,bb=ridge(hp,xp,.007);blk.fc2.weight.copy_((T[26:]@U[:,:sz].T+B@lin).T);blk.fc2.bias.copy_(bb@lin-(hm@T)@U[:,:sz].T);x=x+batches(blk.fc2,h);del both,h
 else:
  # Put pooled residual and hidden ridge predictions through a common linear readout.
  G=torch.cat([x.mean(1)@Vfinal,h.mean(1)],1); std=G.std(0).clamp_min(.005); R,b=margin_readout(G/std);R=R/std[:,None];L=R[:30].T@Vfinal.T;Rw=R[30:];pseudo=torch.linalg.pinv(L.double(),rtol=1e-4);blk.fc2.weight.copy_((pseudo@Rw.T.double()).float());blk.fc2.bias.copy_(A*4000);m.norm.weight.fill_(1); m.head.weight.copy_(L*(4011/32**.5));m.head.bias.copy_(b)
 print('stage',l,flush=True)
torch.save({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},'programmed.pt')
