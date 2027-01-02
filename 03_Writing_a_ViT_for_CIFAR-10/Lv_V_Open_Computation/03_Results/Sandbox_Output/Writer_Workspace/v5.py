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
p=position_encoding()[0].to(dev).double(); pc=p-p.mean(1,keepdim=True); p0=pc-pc.mean(0)
coord=torch.arange(8,device=dev,dtype=torch.float64)*10**(-.5);ax=torch.stack((coord.cos(),coord.sin()),1);targ=torch.cat([ax[:,None].expand(8,8,2),ax[None].expand(8,8,2)],-1).reshape(64,4);D=torch.linalg.solve(p0.T@p0+I(32)*2e-5,p0.T@(targ-targ.mean(0))); Q=torch.linalg.qr(torch.cat([torch.ones((32,1),device=dev,dtype=p.dtype),D],1),mode='complete')[0];A=Q[:,5]; U=Q[:,6:]; Pbias=-pc.mean(0)+A*11.;d0=26
# Establish initial color and patch detail axes from fitting patch covariance.
def patches(t):return F.unfold(t.float()/127.5-1,(4,4),stride=4).transpose(1,2)
t=patches(raw[:2200]).reshape(-1,48).double(); mu=t.mean(0);e,v=torch.linalg.eigh(cov(t-mu));W=(v[:,-d0:].flip(1)*(e[-d0:].flip(0)+.014).rsqrt())*1.5
m.patch.weight.copy_((U[:,:d0]@W.T).reshape(32,3,4,4));m.patch.bias.copy_(Pbias-U[:,:d0]@(mu@W)); x=batches(lambda t:m.patch(t.float()/127.5-1).flatten(2).transpose(1,2)+m.positions,raw);del raw,t
# Decode the first harmonic independently of token contrast. Dot products subtract two at the matched key.
const=A/11.; dc=(D+const[:,None]*targ.mean(0)).float(); const=const.float();U=U.float();A=A.float()
# Image-level ridge quadratic score matrices in standardized local coordinates.
def qfit(z,reg=.055):
 d=z.shape[-1]; ij=torch.triu_indices(d,d,device=dev); f=batches(lambda t:torch.cat([t.mean(1),(t.transpose(1,2)@t/64)[:,ij[0],ij[1]]],1),z)
 B,b=ridge(f,.63*soft[:len(f)]+.37*Y[:len(f)],reg); M=torch.zeros((10,d,d),device=dev);M[:,ij[0],ij[1]]=B[d:].T;M=(M+M.transpose(1,2))*.5
 return B[:d],M
def field_proj(x,z,blk,l):
 # Design the 4 low-rank convolutional taps jointly from the wide field's predictive subspace.
 def gather(t):
  p=blk.qkv(t).reshape(len(t),64,3,4,8);q,k,v=p.permute(2,0,3,1,4).unbind(0); att=(q@k.transpose(-1,-2)/8**.5).softmax(-1);return (att@(t@U)[:,None]).transpose(1,2).reshape(len(t),64,4,26)
 n=2400;g=batches(gather,z[:n]); center=x[:n]@U;ms=[];ws=[];inputs=[]
 for arr in (center,*g.unbind(2)):
  mu,w=whiten(arr,.05);ms.append(mu);ws.append(w);inputs.append((arr-mu)@w)
 cat=torch.cat(inputs,2);mc,wc=whiten(cat,.09);Z=((cat-mc)@wc).reshape(-1,130);T=torch.cat([ts[l][:n],.4*ts[1-l][:n]],2).reshape(len(Z),-1);C=Z.T@T/len(Z);H1=C@C.T
 tr=torch.linalg.eigh(cov(T))[1][:,-24:].float();out=T@tr;weights=out.T.detach();H2=H1*0
 for y in weights:
  M=Z.T@(y[:,None]*Z)/len(Z);H2+=M@M.T
 G=H1/H1.trace()+H2/H2.trace()*1.4;ev,V=torch.linalg.eigh(G.double());F0=(wc@V[:,-26:].flip(1).float()).reshape(5,26,26); L,d,R=torch.linalg.svd(F0[0].double());pinv=(R.T*(1/d.clamp_min(d.median()*.75)))@L.T;mtx=pinv.float()@torch.linalg.inv(ws[0]); bias=U[:,0]*0;ops=[]
 for j in range(4):
  # Truncate each desired shift to the 8-dimensional head budget (in value covariance units).
  M=F0[j+1]@mtx; left,sval,right=torch.linalg.svd(M.double());left=left[:,:8].float();right=(sval[:8,None]*right[:8]).float();W=ws[j+1]@left;blk.qkv.weight[64+8*j:72+8*j].copy_(W.T@U.T);blk.qkv.bias[64+8*j:72+8*j].copy_(-ms[j+1]@W);ops.append(right)
 P=torch.cat(ops,0).T;blk.proj.weight.copy_(U@P);# residual alignment fixes the zero-offset coefficient to identity
 return batches(lambda t:blk(t)[0],x)  # fc2 is still zero
for l,blk in enumerate(m.blocks):
 blk.norm1.weight.fill_(1);blk.norm2.weight.fill_(1); z=batches(blk.norm1,x);offs=[(-1,-1),(-1,1),(1,-1),(1,1)]; relative=1 if l==0 else 1.45; strength=9 if l==0 else 5.5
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
  R,b=ridge(torch.cat(Pc,1),.45*Y+.55*soft,.055); gg=[]
  for h in range(4):
   mat=R[h*32:h*32+32];vec=torch.linalg.svd(mat.double(),full_matrices=False)[0][:,:8].float(); W=bWs[h]@vec;blk.qkv.weight[64+8*h:72+8*h].copy_(W.T);blk.qkv.bias[64+8*h:72+8*h].copy_(-bms[h]@W);gg.append(Pc[h]@vec)
  g=torch.cat(gg,1);gm,gw=whiten(g,.013);gn=(g-gm)@gw; R,b=ridge(gn,Y,.04);B1=torch.linalg.svd(R.double(),full_matrices=True)[0].float();G=cov(gn@B1[:,9:]);v=torch.linalg.eigh(G)[1][:,-5:].float();T=gw@torch.cat((B1[:,:9],B1[:,9:]@v),1); W=T*4.; V=Vfinal[:,16:];blk.proj.weight.copy_(V@W.T);blk.proj.bias.copy_(-V@(gm@W));x=x+blk.proj(g)[:,None];del z
 else:
  for h,(dr,dc0) in enumerate(offs):
   rr=torch.zeros((4,4),device=dev)
   for j,off in [(0,dr),(2,dc0)]:
    a=off*relative*10**(-.5);rr[j:j+2,j:j+2]=torch.tensor([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]],device=dev)
   q=blk.qkv.weight[h*8:h*8+8]; k=blk.qkv.weight[32+h*8:32+h*8+8];sc=(strength*8**.5)**.5*2.65;q[:4].copy_(rr@dc.T*sc);k[:4].copy_(dc.T*sc);q[4].copy_(const*sc);k[4].copy_(-2*const*sc)
   blk.qkv.weight[64+8*h:72+8*h].copy_(U[:,:8].T)
  def mix(t):
   packed=blk.qkv(t).reshape(len(t),64,3,4,8);q,k,v=packed.permute(2,0,3,1,4).unbind(0);return (((q@k.transpose(-1,-2)/8**.5).softmax(-1)@v).transpose(1,2)).reshape(-1,64,32)
  x=field_proj(x,z,blk,l);del z
 z=batches(blk.norm2,x);mu,W=whiten(z,.035); num=32000;zw=(z[:num]-mu)@W;B,M=qfit(zw,.065);del zw
 # Five supervised quadratic axes per class; six broad non-class-specific axes.
 dirs=[]
 for mat in M:
  ev,vec=torch.linalg.eigh(mat.double());dirs.append(vec[:,ev.abs().argsort(descending=True)[:5]].float())
 J=M.transpose(0,1).reshape(32,-1);ev,vec=torch.linalg.eigh((J@J.T).double()); dirs.append(vec[:,-6:].float()); T=torch.cat(dirs,1);Fm=W@T*1.9; fb=-mu@Fm-.9
 blk.fc1.weight.copy_(Fm.T);blk.fc1.bias.copy_(fb);h=batches(lambda a:F.gelu(blk.fc1(a)),z);del z
 if l<2:
  # Regional regressions identify a compact set of useful texture directions.
  r,c=torch.meshgrid(torch.arange(8,device=dev),torch.arange(8,device=dev),indexing='ij'); masks=torch.stack([torch.ones_like(r),r<3,r>=5, ((r-3.5)**2+(c-3.5)**2)<10]).float().reshape(4,64);masks/=masks.sum(1,keepdim=True)
  hm,hw=whiten(h,.035); regfeat=batches(lambda a:(masks@((a-hm)@hw)).flatten(1),h);coef,_=ridge(regfeat,Y,.1);J=coef.reshape(4,56,10).transpose(0,1).reshape(56,-1); _,vec=torch.linalg.eigh((J@J.T).double());T=hw@vec[:,-d0:].flip(1).float();v=(h[:1000]-hm)@T;T=T/v.std((0,1)).clamp_min(.3)*1.85
  # Include local evidence carried by the dense fitting targets, not just image labels.
  ht=((h[:6000]-hm)@hw).reshape(-1,56); target=torch.cat([ts[l][:6000],ts[1-l][:6000]*.35],2).reshape(len(ht),-1);Mc=ht.T@target/len(ht);A0=J@J.T;A1=Mc@Mc.T;ev,vec=torch.linalg.eigh((A0/A0.trace()+A1/A1.trace()*2.5).double());T=hw@vec[:,-d0:].flip(1).float();T=T/(((h[:1200]-hm)@T).std((0,1)).clamp_min(.3))*1.85
  # Cancel the old residual in the writable appearance subspace by projection onto GELU activations.
  hs=h[:1800].reshape(-1,56);xs=x[:1800].reshape(-1,32)@U;Bw,bb=ridge(hs,xs,.005); weights=T@U[:,:d0].T-Bw@U.T;bias=-(hm@T)@U[:,:d0].T-bb@U.T;blk.fc2.weight.copy_(weights.T);blk.fc2.bias.copy_(bias);x=x+batches(blk.fc2,h);del h;torch.cuda.empty_cache()
 else:
  # Put pooled residual and hidden ridge predictions through a common linear readout.
  G=torch.cat([x.mean(1)@Vfinal,h.mean(1)],1); std=G.std(0).clamp_min(.005); R,b=ridge(G/std,.6*Y+.4*soft,.025);R=R/std[:,None];L=R[:30].T@Vfinal.T;Rw=R[30:];pseudo=torch.linalg.pinv(L.double(),rtol=1e-4);blk.fc2.weight.copy_((pseudo@Rw.T.double()).float());blk.fc2.bias.copy_(A*4000);m.norm.weight.fill_(1); m.head.weight.copy_(L*(4011/32**.5));m.head.bias.copy_(b)
 print('stage',l,flush=True)
torch.save({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},'programmed.pt')
