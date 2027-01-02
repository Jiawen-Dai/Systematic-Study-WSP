import torch,math
from inference import position_encoding
s=torch.load('init_zero.pt',map_location='cpu',weights_only=True)
for k in s:
 if '.norm' in k and k.endswith('weight') or k=='norm.weight': s[k].fill_(2**18)
ref=29
s['patch.bias']-=position_encoding()[0].mean(0)
s['patch.bias'][30]+=2**20;s['patch.bias'][31]-=2**20
D=torch.eye(33);one=D[-1]
def raw(i):return D[i]-D[ref]
def reg(i,g):return raw(i)/g
P=[*range(4,16),*range(20,29)]
def p(i):return reg(P[i],16)
def coord(i):return raw(i)+one*(position_encoding()[0,:,i].mean()-position_encoding()[0,:,ref].mean()+position_encoding()[0,:,ref].mean()) # ref centered so add i's mean
axes=[0,16]
def sin(a,k,o=0):
 f=[1.,10**-.5][k];return coord(a+2*k)*math.cos(f*o)-coord(a+2*k+1)*math.sin(f*o)
def cos(a,k,o=0):
 f=[1.,10**-.5][k];return coord(a+2*k+1)*math.cos(f*o)+coord(a+2*k)*math.sin(f*o)
def wmat(name,row,e):
 s[name+'.weight'][row]=e[:32];s[name+'.bias'][row]=e[32]
def att(b,h,qk,vs,projs):
 pre=f'blocks.{b}.'
 for i,(q,k) in enumerate(qk):
  wmat(pre+'qkv',8*h+i,q*math.sqrt(8));wmat(pre+'qkv',32+8*h+i,k)
 for i,v in enumerate(vs):
  wmat(pre+'qkv',64+8*h+i,v)
  for dest,sc in projs[i]: s[pre+'proj.weight'][dest,8*h+i]+=sc
used=[0]*3
def unit(b,e,dests):
 n=used[b];assert n<56,(b,n);used[b]+=1;pre=f'blocks.{b}.';wmat(pre+'fc1',n,e)
 for i,sc in dests:s[pre+'fc2.weight'][i,n]+=sc
# Convolution descriptors; R,G,B input [-1,1].
Y=torch.tensor([.27,.54,.19]); Red=torch.tensor([1.,-1.,0.]); Blue=torch.tensor([-.5,-.5,1.]); mask=torch.ones(4,4);Haar=torch.tensor([-1.,-1,1,1]);fine=torch.tensor([-1.,1,-1,1]);dct2=torch.tensor([1.,-1,-1,1]);ones=torch.ones(4)
filters=[(Y,mask),(Red,mask),(Blue,mask),(Y,torch.outer(Haar,ones)),(Y,torch.outer(ones,Haar)),(Y,torch.outer(Haar,Haar)),(Y,torch.outer(fine,ones)),(Y,torch.outer(ones,fine)),(Y,torch.outer(dct2,Haar)),(Y,torch.outer(Haar,dct2))]
for i,(col,filt) in enumerate(filters):s['patch.weight'][P[i]]=col[:,None,None]*filt
# Directional local sampling and row/column border contexts.
for h in range(4):
 qk=[]
 for a,o in [(0,-1 if h==1 else 0),(16,-1 if h==0 else 0)]:
  if h==2 and a==16 or h==3 and a==0:
   qk.append((one,-4*cos(a,1,3.5)));continue
  for k,st in enumerate([5.,16.]):qk.extend([(st*sin(a,k,-o),sin(a,k)),(st*cos(a,k,-o),cos(a,k))])
 inds=[[10],[11],[12,13,14],[15,16,17]][h];att(0,h,qk,[p(i) for i in range(len(inds))],[[(P[t],16.)] for t in inds])
# p0..p2 color basis. p3/4 principal axis, p5 fine-scale contrast.
# p6 and p7 color distance to horizontal and vertical ends, p8 axiality.
for i in range(3,12):
 unit(0,p(i)+8*one,[(P[i],-16.)]);s['blocks.0.fc2.bias'][P[i]]+=16.*8

def mag(e,i,c):
 for sg in [-1,1]:unit(0,120*sg*e,[(P[i],16*c/120)])
mag(p(3),3,1.5);mag(p(0)-p(11),3,.5);mag(p(4),4,1.5);mag(p(0)-p(10),4,.5)
for i in [5,6,7,8,9]:mag(p(i),5,[.6,.8,.8,.5,.5][i-5])
for dst,i in [(6,12),(7,15)]:
 for j,w in enumerate([1,.35,.35]):mag(p(j)-p(i+j),dst,w)
for z,w in [(p(3)+p(4),.7071),(p(3)-p(4),.7071),(p(3),-1),(p(4),-1)]:mag(z,8,w)
mag(p(1),9,1);mag(p(2),9,1)
unit(0,50*(-p(1)-.25*p(2)),[(P[10],16/50)])
unit(0,40*(p(1)-.18*one),[(P[11],16/40)])
# Context-dependent second block. Allocate fresh values on scratch 12..20,
# and use affine combinations for relative contrast at each token.
def puthead(h,qk,values,start):att(1,h,qk,values,[[(P[start+j],256)] for j in range(len(values))])
def r(i):return reg(P[i],256)
rough=p(3)+p(4)+p(5)
puthead(0,[],[p(0),rough],12)
# near-side luma/texture on same row
qk=[(one,-4*cos(16,1,3.5))]+[(6*fn(0,1),fn(0,1)) for fn in [sin,cos]]
puthead(1,qk,[p(0),rough],14)
# local surround
qk=[(3*fn(a,1),fn(a,1)) for a in [0,16] for fn in [sin,cos]]
puthead(2,qk,[p(0),rough],16)
# opposite luma for bilateral similarity in each row
qk=[]
for k,st in enumerate([1.,12.]):qk.extend([(st*sin(0,k),sin(0,k)),(st*cos(0,k),cos(0,k)),(-st*sin(16,k,7),sin(16,k)),(st*cos(16,k,7),cos(16,k))])
puthead(3,qk,[p(0),p(1),p(2)],18)
# local clipped measurements to be pooled spatially in block 3.
Z={};gx=2048.
def zfeat(name,e,lo=-1.,hi=1.):
 i=len(Z);Z[name]=reg(P[i],gx);unit(1,5*(e-lo*one),[(P[i],gx/5)]);unit(1,5*(e-hi*one),[(P[i],-gx/5)]);s['blocks.1.fc2.bias'][P[i]]+=lo*gx
# Soft histograms on chroma, brightness and roughness. Opposite halves
# cannot both carry mass; a remaining middle bin is implicit.
for name,e in [('bp',3*p(2)),('bm',-3*p(2)),('rp',4*p(1)),('rm',-4*p(1)),('lp',1.6*p(0)),('lm',-1.6*p(0))]:zfeat(name,e,0,1)
zfeat('smooth',1.2*one-5*rough,0,1);zfeat('sharp',2.5*rough-.6*one,0,1)
zfeat('h',8*(p(3)-p(4)));zfeat('axis',70*p(8));zfeat('layer',3*(p(7)-p(6)))
zfeat('focus',4*(rough-r(13)));zfeat('foreground',2*p(6),0,1);zfeat('torso',3*(r(14)-p(0)))
xc=cos(16,1,3.5);yc=cos(0,1,5.)
zfeat('wheel',5*(r(16)-p(0))+6*(yc-one)+1.5*(one-xc),0,1)
zfeat('leg',8*p(4)-5*p(3)+5*(cos(0,1,5.6)-one),0,1)
zfeat('fur',8*(p(5)-.25*(p(3)+p(4))))
zfeat('snout',5*(r(16)-p(0))+4*(cos(0,1,4.5)-one)+6*(xc-one),0,1)
zfeat('hull',4*(r(16)-p(0))+4*(cos(0,1,5.4)-one),0,1)
# Material emission tickets ordered for each independent histogram:
# blue/neutral/yellow; red/neutral/green; bright/mid/dark; smooth/mid/sharp.
materials={
 'sky':[[6,5,1],[1,7,4],[7,4,1],[9,2,1]], 'cloud':[[2,9,1],[1,10,1],[8,3,1],[8,3,1]],
 'sea':[[6,5,1],[1,8,3],[2,5,5],[4,5,3]], 'grass':[[1,3,8],[1,5,6],[3,5,4],[3,5,4]],
 'wood':[[1,4,7],[2,5,5],[2,5,5],[3,4,5]],'earth':[[1,3,8],[4,6,2],[2,6,4],[2,5,5]],
 'leafblur':[[1,3,8],[1,3,8],[3,6,3],[9,2,1]],'plain':[[2,7,3],[2,8,2],[3,6,3],[6,4,2]],
 'room':[[1,7,4],[3,8,1],[4,4,4],[3,5,4]],'road':[[2,7,3],[2,8,2],[2,6,4],[5,4,3]],
 'town':[[2,7,3],[2,8,2],[3,4,5],[2,4,6]],'car':[[2,6,4],[3,8,1],[3,3,6],[2,3,7]],
 'truck':[[2,6,4],[3,8,1],[5,3,4],[2,3,7]],'hull':[[2,7,3],[2,9,1],[3,4,5],[2,4,6]],
 'metal':[[3,8,1],[1,9,2],[5,4,3],[3,5,4]],'fur':[[1,6,5],[4,7,1],[3,5,4],[2,5,5]],
 'pelt':[[1,4,7],[5,6,1],[3,5,4],[3,5,4]],'mottle':[[1,3,8],[3,6,3],[2,5,5],[2,5,5]],
 'feather':[[2,5,5],[3,6,3],[3,4,5],[2,5,5]],'whitefur':[[1,8,3],[2,9,1],[6,4,2],[2,6,4]]}
# Three regions per scene. More than one material in a region denotes a
# mixture, e.g. an airplane partially occludes sky in the center region.
scenes=[
 [('sky cloud','metal sky','sky cloud'),('cloud','metal town','plain cloud road')],
 [('town wood','car car town','road car'),('town plain','car car','road road')],
 [('leafblur plain','feather leafblur','leafblur wood'),('sky plain','feather plain','plain grass')],
 [('room','fur room','room fur'),('plain room','fur fur plain','plain room')],
 [('wood grass','pelt wood','grass wood'),('plain wood','pelt earth','earth wood')],
 [('room plain','pelt fur','room plain'),('wood plain','pelt whitefur','grass plain')],
 [('earth wood','mottle earth','earth mottle'),('grass earth','mottle grass','grass earth')],
 [('sky cloud wood','pelt grass','grass grass earth'),('town wood','pelt pelt','earth grass')],
 [('cloud sky','hull cloud sea','sea sea'),('town cloud','hull sea town','sea road')],
 [('sky town','truck truck','road truck'),('cloud town','truck town','road town')]]
# Per-bank linear combination of histogram coordinates keeps 20 full
# likelihoods plus shape signals in only 29 output registers.
refs=torch.tensor([[2.,7,3],[2,8,2],[3,6,3],[4,4,4]])/12
weights=[1.,.85,.65,.75];G=32768.
def likelihood(region):
 m=sum(torch.tensor(materials[k],dtype=torch.float32) for k in region.split())/(12*len(region.split()));m=.80*m+.20*refs
 ll=(m/refs).log()*torch.tensor(weights)[:,None]
 const=ll[:,1].sum();v=(ll[:,[0,2]]-ll[:,1,None]).reshape(8)
 return v,const
modes=[[20*0. for j in range(2)] for c in range(10)]
C=torch.zeros(20);chars=['bp','bm','rp','rm','lp','lm','smooth','sharp']
geom={}
for h,key in enumerate([8*cos(0,1,0.)-2*cos(16,1,3.5),5*cos(0,1,3.65)+5*cos(16,1,3.5),10*cos(0,1,7)]):
 vs=[Z[k] for k in chars];pro=[[] for k in chars];w=[1.,1.15,1.][h]
 for c in range(10):
  for j in range(2):
   n=2*c+j;v,b=likelihood(scenes[c][j][h]);C[n]+=b*w
   for t in range(8):pro[t].append((n,G*w*float(v[t])))
 # also keep the signed lower/upper/center light moment for contrasts
 for t,sgn in [(4,1),(5,-1)]:
  for n,wt in ([(27,1),(28,1)] if h==0 else [(28,-2)] if h==1 else [(27,-1),(28,1)]):pro[t].append((n,G*sgn*wt))
 att(2,h,[(one,key)],vs,pro)
channels=['h','axis','layer','fur','leg','wheel','snout','hull']
# blend lower layer/leg and wheel/hull evidence for a road part vote
att(2,3,[],[Z[k] for k in channels], [[(20+i,G)] if i<7 else [(25,G*.5)] for i,k in enumerate(channels)])
for i,k in enumerate(channels[:7]):geom[k]=reg(20+i,G)
geom['horizon']=reg(27,G);geom['sil']=reg(28,G)
# Relative, hand-designed shape likelihood. h/layer register axial geometry
# at fine and scene scales, whereas a locally varied texture favors animals.
# Table columns: h, axiality, layer, fine texture, leg, wheel, snout, top-bottom, silhouette.
shape=[
 [.35,.5,.4,-.2,-.1,-.6,-.5,-.35,.4],
 [1.2,1.1,.8,-.5,-.2,1.,-.4,-.4,-.3],
 [-.4,-.6,-.15,.15,-.3,-.5,-.4,-.1,.15],
 [-.35,-.4,-.3,.9,-.3,-.2,0,-.25,-.1],
 [.1,-.45,.15,.2,.6,-.2,-.5,-.35,-.1],
 [-.85,-.45,-.3,.25,-.1,-.2,.9,-.25,-.15],
 [-.3,-.65,-.3,.5,-.5,-.15,-.25,-.4,-.25],
 [-.1,-.4,.05,-.3,1.,-.15,-.5,.5,.45],
 [1.3,.9,1.15,-.25,-.3,.4,-.6,.7,-.15],
 [.9,1.2,.65,-.5,-.1,.85,-.3,.85,.4]]
for c in range(10):
 i=2*c;j=i+1;g=65536.;a=reg(i,G)+C[i]*one;b=reg(j,G)+C[j]*one
 # Remove score i's residual in same affine as adding b
 se=sum(v*e for v,e in zip(shape[c],geom.values()))
 unit(2,16*one+b+se-reg(i,g),[(i,g)]);s['blocks.2.fc2.bias'][i]-=16*g
 unit(2,4*(a-b),[(i,g/4)])
 s['head.weight'][c]=reg(i,g)[:32];s['head.bias'][c]=1
print(used);torch.save(s,'programmed.pt')
