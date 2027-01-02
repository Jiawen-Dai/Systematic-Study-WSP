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
zfeat('l',p(0)*1.5);zfeat('blue',p(2)*3);zfeat('leaf',(-p(1)-.23*p(2))*4)
zfeat('warm',p(1)*4);zfeat('yellow',(-p(2)+.2*p(1))*4,0,1)
zfeat('h',7*(p(3)-p(4)));zfeat('axis',60*p(8));zfeat('layer',2.5*(p(7)-p(6)))
zfeat('focus',4*(rough-r(13)));zfeat('smooth',one-5*(rough+.5*p(5)),0,1)
zfeat('dark',(r(16)-p(0))*4);zfeat('subject',p(6)*2.5,0,1)
zfeat('sharp',rough*3,0,1);zfeat('sat',p(9)*3,0,1)
zfeat('torso',(r(14)-p(0))*3);zfeat('paint',p(11)*6,0,1)
zfeat('furry',8*(p(5)-.25*(p(3)+p(4))))
# symmetry relative to local surround contrast (a signed feature)
i=len(Z);Z['sym']=reg(P[i],gx)
for e,w in [(p(0)-r(18),-2),(p(0)-r(16),2)]:
 for sg in [-1,1]:unit(1,30*sg*e,[(P[i],gx*w/30)])
# y-aware facial/body geometry: localized dark patches. Center-lower darkness
# contrasts with annulus; central strip covers a snout, outer lower flanks wheels.
xc=cos(16,1,3.5);yc=cos(0,1,4.6)
zfeat('nose',4*(r(16)-p(0)) - 4*(1-xc[32])*0*one + 8*(xc-one)+6*(yc-one),0,1)
zfeat('leg',p(4)*6 - p(3)*4 + 5*(cos(0,1,5.8)-one),0,1)
# Four spatial pools. Output variables expressed in comparable bounded units.
G=32768.;X={}
def pool(h,names,suffix,start,key):
 vs=[Z[q] for q in names.split()];att(2,h,[(one,key)] if key is not None else [],vs,[[(start+j,G)] for j in range(len(vs))]);
 for j,q in enumerate(names.split()):X[suffix+q]=reg(start+j,G)
pool(0,'h axis layer subject sym furry paint nose','',0,None)
pool(1,'l blue leaf sharp smooth sat torso','t',8,8*cos(0,1,.55)-2*cos(16,1,3.5))
pool(2,'l blue leaf warm focus torso sym','c',15,6*cos(0,1,3.7)+5*cos(16,1,3.5))
pool(3,'l blue leaf sharp h leg yellow','b',22,8*cos(0,1,6.65))
# Additional derived attributes
X['sky']=X['tl']-X['bl'];X['obj']=X['tl']+X['bl']-2*X['cl'];X['warmbody']=-X['cleaf']+.5*(X['tleaf']+X['bleaf']);X['dry']=.5*(X['tblue']+X['bblue'])-X['cblue'];X['calm']=1.5*X['tsmooth']+.5*one-X['bsharp'];X['rough']=X['tsharp']+X['bsharp']-one;X['backwarm']=.5*(X['tleaf']+X['bleaf'])-X['cleaf']
def lin(txt):
 z=0*one
 for term in txt.split():
  k,v=term.split(':');z+=float(v)*(one if k=='bias' else X[k])
 return z
# Pairwise contests: prefer semantic tests specific to the two alternatives.
# For example, coloring matters less than geometry for a truck vs a car.
g=65536.;dst={c:28-c for c in range(10)};cars=[0,1,8,9];anim=[2,3,4,5,6,7]
for c,i in dst.items():
 unit(2,reg(i,g)+4*one,[(i,-g)]);s['blocks.2.fc2.bias'][i]+=4*g
 s['head.weight'][c]=reg(i,g)[:32];s['head.bias'][c]=1

def contest(e,pos,neg,wt,cap=True):
 if type(pos)==int:pos=[pos]
 if type(neg)==int:neg=[neg]
 signs=[(dst[c],wt*g*(1 if c in pos else -1)) for c in pos+neg]
 if cap:
  for sg in [1,-1]:unit(2,5*(e+sg*one),[(i,v*sg/5) for i,v in signs])
  for i,v in signs:s['blocks.2.fc2.bias'][i]-=v
 else:
  unit(2,e+12*one,signs)
  for i,v in signs:s['blocks.2.fc2.bias'][i]-=v*12
contest(lin('h:1.5 axis:1 layer:.9 tblue:.55 bblue:.55 tleaf:-.3 bleaf:-.35'),cars,anim,.9,False)
ctests={
(0,1):'calm:1.2 tblue:.65 bblue:.8 bl:1 cfocus:.4',
(0,8):'calm:.7 bh:-1.2 layer:-.65 bl:1 sky:-.7 obj:.8',
(0,9):'calm:1.25 tblue:.6 bblue:.9 bl:1 axis:-.4',
(1,8):'tl:-.85 bblue:-1.2 sky:-.8 bh:-.35 rough:.7',
(1,9):'tl:-1.15 sky:-.75 obj:-.55 bh:.35 cl:-.45',
(8,9):'calm:.6 bblue:1.4 bh:1 layer:.8 bsharp:-.7 cl:-.45'}
atests={
(2,3):'tleaf:.85 bleaf:.65 tblue:.55 bblue:.4 calm:1.3 cfocus:.65 csym:-.75',
(2,4):'calm:1.2 cfocus:1.1 bblue:.65 tblue:.5 h:-.6 warmbody:-.65',
(2,5):'tleaf:.85 bleaf:.5 calm:1.2 cfocus:.7 csym:-.7 tblue:.75',
(2,6):'calm:1.0 cfocus:.8 tblue:1.15 bblue:1.15 tleaf:.8 cy_dummy:0 bias:.4',
(2,7):'calm:1 cfocus:.65 bblue:1.1 tblue:.35 obj:-.65 warmbody:-1 sky:-.5',
(3,4):'tleaf:-1.25 bleaf:-1 bblue:.6 h:-.7 csym:.6 warmbody:-.6',
(3,5):'cl:.65 cblue:.55 furry:.75 h:.75 tl:.55 nose:-3',
(3,6):'tblue:.65 bblue:1.1 cblue:.75 tleaf:-.75 cl:.65 csym:.6 h:-.55',
(3,7):'bleaf:-1 tleaf:-.65 sky:-.5 bblue:.75 h:-.65 warmbody:-.65 csym:.65',
(4,5):'tleaf:1.3 bleaf:1 h:1 tl:-.5 cwarm:-.45 csym:-.55',
(4,6):'tleaf:1 bleaf:.65 warmbody:.6 ctorso:.65 cblue:.4 byellow:-.45 h:.8',
(4,7):'tleaf:1.3 tl:-.7 sky:-.9 warmbody:-.65 obj:-.8 rough:-.35',
(5,6):'tblue:.7 bblue:.85 cwarm:1 h:-1.2 csym:.55 cfocus:.4 tleaf:-.65',
(5,7):'bleaf:-.9 sky:-.9 h:-1.15 obj:-.5 warmbody:-.6 csym:.5',
(6,7):'warmbody:-1.2 tblue:-1 obj:-.8 sky:-.7 bleaf:-.35 bleg:-.65 cblue:-.4'}
X['cy_dummy']=0*one
for bank,wt in [(ctests,1/3),(atests,1/5)]:
 for (i,j),expr in bank.items():contest(lin(expr),i,j,wt)
print(used);torch.save(s,'programmed.pt')
