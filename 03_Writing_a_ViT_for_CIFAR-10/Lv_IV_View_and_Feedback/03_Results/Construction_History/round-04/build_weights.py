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
# block 0 samples one adjacent column, one adjacent row, horizontal mirrored location, and local blurred neighborhood.
for h,(dy,dx) in enumerate([(0,-1),(-1,0),(0,0),(0,0)]):
 qk=[]
 for a,offset in [(0,dy),(16,dx)]:
  for k in [0,1]:
   st=[8,24][k] if h!=3 else [0.15,3.][k]
   if h==2 and a==16:
    qk.extend([(-st*sin(a,k,7),sin(a,k)),(st*cos(a,k,7),cos(a,k))]);continue
   qk.extend([(st*sin(a,k,-offset),sin(a,k)),(st*cos(a,k,-offset),cos(a,k))])
 inds=[[10],[11],[12],[13,14,15]][h];att(0,h,qk,[p(i) for i in range(len(inds))],[[(P[t],16.)] for t in inds])
# Block 0 output. Overwrite with identity cancellation. 0..2 retain L, red, blue; 3 horizontal edges,4 vertical edges,5 fine texture,6 mirror diff,7 center-surround contrast,8 green,9 saturated red,10 dark,11 white,12 fine diagonal,13..15 scratch.
for i in range(3,13):
 unit(0,p(i)+8*one,[(P[i],-16.)]);s['blocks.0.fc2.bias'][P[i]]+=16.*8

def mag(e,i,c):
 # smooth absolute value scaled to physical register gain, with narrow dead zone
 for sign in [-1,1]:unit(0,100*sign*e,[(P[i],16.*c/100)])
mag(p(3),3,1.5);mag(p(0)-p(11),3,.50);mag(p(4),4,1.5);mag(p(0)-p(10),4,.50)
for i in [5,6,7,8,9]:mag(p(i),5,[.6,.8,.8,.5,.5][i-5])
mag(p(0)-p(12),6,1);mag(p(0)-p(13),7,1);mag(p(1)-p(14),7,.35);mag(p(2)-p(15),7,.35)
unit(0,24*(-p(1)-.45*p(2)),[(P[8],16/24)])
unit(0,24*(p(1)+.2*p(2)-.16*one),[(P[9],16/24)])
unit(0,12*(-p(0)-.25*one),[(P[10],16/12)]);unit(0,12*(p(0)-.25*one),[(P[11],16/12)])
# axial alignment: signed excess of gradient components in a diagonal basis
for z in [(p(3)+p(4))*.70710678,(p(3)-p(4))*.70710678]:mag(z,12,1)
for z in [p(3),p(4)]:mag(z,12,-1)
# Broadcast four different regional banks. Scale high enough for skip path to be negligible.
G=1024.; F={}
def pool(h,indices,targets,key):
 att(1,h,[(one,key)] if key is not None else [],[p(i) for i in indices], [[(j,G)] for j,name in targets]);
 for j,name in targets:F[name]=reg(j,G)
pool(0,[12,3,4,6,7,9,10,5],list(enumerate('diag H V asym detail paint black fine'.split())),None)
pool(1,[0,1,2,8,3,4,5],list(zip(range(8,15),'tl tr tb tg th tv tf'.split())),5*cos(0,1,.55)-2*cos(16,1,3.5))
pool(2,[0,1,2,8,3,4,5],list(zip(range(15,22),'cl cr cb cg ch cv cf'.split())),4*cos(0,1,3.65)+3*cos(16,1,3.5))
pool(3,[0,1,2,8,3,4,5],list(zip(range(22,29),'bl br bb bg bh bv bf'.split())),7*cos(0,1,6.6))
X={};SCALE=32768.
def feat(name,e):
 i=len(X);X[name]=reg(i,SCALE);unit(1,5*(e+one),[(i,SCALE/5)]);unit(1,5*(e-one),[(i,-SCALE/5)]);s['blocks.1.fc2.bias'][i]-=SCALE
# Color is a mixture of illuminant and surface pigment. Take surface contrasts
# as well as regional opponent components; each normalized chroma unit is half-range.
for u in 'tcb':
 feat(u+'b',F[u+'b']*2.5)
 feat(u+'g',(-F[u+'r']-.3*F[u+'b'])*3)
 feat(u+'l',F[u+'l']*1.5)
 feat(u+'t',(F[u+'f']+.5*(F[u+'h']+F[u+'v'])-.20*one)*4)
feat('h',(F['H']-1.25*F['V'])*10);feat('a',(F['diag']-.036*(F['H']+F['V']))*64)
feat('bh',(F['bh']-1.20*F['bv'])*8);feat('ct',(2*F['cf']-F['tf']-F['bf'])*6) if False else None
feat('object',(2*F['cf']-F['tf']-F['bf'])*6)
feat('symmetric',(F['detail']-F['asym'])*4)
feat('skyline',(F['tl']-F['bl'])*2)
feat('darkbody',(F['tl']+F['bl']-2*F['cl'])*1.8)
feat('ruddy',(2*F['cr']-F['tr']-F['br'])*3)
feat('dry',(F['tb']+F['bb']-2*F['cb'])*3)
feat('paint',F['paint']*8)
# Hand-specified scene archetypes in physical attributes. Signed color codes
# describe materials (sky, sea, grass, earth, asphalt, fur), not sample centroids.
# Unspecified attribute axes have the origin as the broad reference state.
proto=[
 ['tb:1 bb:.8 cb:.35 tl:.45 bl:.45 tg:-.2 bg:-.2 h:.45 bt:-1 tt:-1 object:.7 darkbody:.8 a:.1', 'tb:.15 bb:.1 tl:.65 bl:.45 h:.3 tt:-1 bt:-.7 ct:.1 object:.8 darkbody:.8 a:.3'],
 ['bl:-.65 tl:-.15 cl:-.3 h:1 a:.8 bh:.65 ct:.8 object:.3 bt:.2 skyline:.4', 'h:.8 a:.8 bh:.7 ct:.8 object:.6 paint:.8 ruddy:.5 bl:-.5 darkbody:-.2'],
 ['tg:.85 bg:.7 tb:-.35 bb:-.4 h:-.4 a:-.6 tt:-.8 bt:-.6 object:.8 dry:.6', 'tb:.65 bb:.35 h:-.5 a:-.55 tt:-.6 bt:-.65 object:.6 darkbody:.7 ruddy:.5'],
 ['tb:-.25 bb:-.25 cb:-.25 h:-.45 a:-.5 ct:.65 object:.45 symmetric:.5 tg:-.35 bg:-.35', 'tb:-.1 bb:-.2 tl:.35 bl:.3 h:-.5 a:-.4 ct:.3 object:.45 symmetric:.6 darkbody:.6'],
 ['tg:.8 bg:.85 cg:.2 tb:-.65 bb:-.7 cb:-.65 tl:-.45 h:.15 a:-.55 tt:.5 bt:.5 ruddy:.65', 'tb:-.55 bb:-.6 cb:-.5 tg:.45 bg:.35 cg:-.05 tl:-.5 h:.1 a:-.3 tt:-.2 ruddy:.5 object:.3'],
 ['tb:-.35 bb:-.4 cb:-.5 cg:-.65 h:-.8 a:-.55 cl:.25 ct:.55 symmetric:.3 object:.55', 'bg:.6 tg:.25 tb:-.45 bb:-.5 cb:-.5 cg:-.55 h:-.7 a:-.4 ct:.65 darkbody:.4 ruddy:.8'],
 ['tb:-.85 bb:-.9 cb:-1 tl:-.4 bl:-.2 tt:.3 bt:.55 h:-.15 a:-.35 cg:.35', 'tb:-.75 bb:-.75 cb:-1 tg:-.25 bg:-.35 cg:-.6 tl:-.5 bt:.3 h:-.15 a:-.4 dry:.5'],
 ['tl:.65 tb:.35 bb:-.7 bg:.85 cg:-.45 cb:-.6 h:.1 a:-.45 skyline:.65 ruddy:.8 darkbody:.6 bh:-.65', 'bg:.6 bb:-.55 tb:-.45 cb:-.55 cl:-.45 tg:.35 ruddy:.8 darkbody:.55 h:-.2 bh:-.75 a:-.45'],
 ['tb:.35 bb:.85 cb:.2 tl:.7 bl:-.35 h:1 a:.55 bh:1 tt:-.75 skyline:.9 object:.4', 'tb:.15 bb:.3 tl:.5 bl:-.4 h:1 a:.55 bh:1 skyline:.8 tt:-.3 bt:.55'],
 ['tb:.5 tl:.7 bl:-.5 h:.65 a:1 skyline:1 ct:.6 tt:-.1 bt:.25', 'tb:.1 tl:.4 bl:-.4 h:.6 a:1 skyline:.6 ct:.55 paint:.6 darkbody:.65 ruddy:.5']]
W={'h':2,'a':1.5,'tg':1.4,'bg':1.4,'bb':1.4,'tb':1.4}
def score(spec):
 e=0*one
 for word in spec.split():
  k,v=word.split(':');v=float(v);e+=W.get(k,1)*v*(X[k]-.5*v*one)
 return e
# Use a shared competition only for the vehicle hierarchy, where hypotheses
# differ primarily by horizon, presence of open space, and structural edges.
subcars={c: 0*one for c in [0,1,8,9]}
road=(X['ct']+.75*X['bt']+.8*X['tt']-.8*X['bb']-.6*X['tb']-X['bl'])/3
air=(X['bl']-X['skyline']-.65*X['bh']+X['darkbody']-X['bt'])/3
truck=(X['tl']+X['skyline']+.4*X['darkbody']-.5*X['bh'])/2
for c in subcars:subcars[c]=(road if c in [1,9] else -road)+(air if c==0 else -air if c==8 else truck if c==9 else -truck)
# Subtract a common animal reference (the family-average expert).
animal=[2,3,4,5,6,7];av=sum((score(proto[c][0])+score(proto[c][1]))*.5 for c in animal)/len(animal)
trans=(1.3*X['h']+.85*X['a']+.6*(X['tb']+X['bb'])-.4*(X['tg']+X['bg']))
for c in range(10):
 i=28-c;g=2**16
 if c in subcars: b=subcars[c]+trans
 else:
  a,b=[.63*(score(t)-av)-trans for t in proto[c]]
  unit(2,6*(a-b),[(i,g/6)])
 unit(2,b+24*one,[(i,g)]);s['blocks.2.fc2.bias'][i]-=24*g
 unit(2,reg(i,g)+4*one,[(i,-g)]);s['blocks.2.fc2.bias'][i]+=4*g
 s['head.weight'][c]=reg(i,g)[:32];s['head.bias'][c]=1
print(used);torch.save(s,'programmed.pt')
