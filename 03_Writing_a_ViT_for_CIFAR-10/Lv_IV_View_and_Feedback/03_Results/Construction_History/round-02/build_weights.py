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
pool(0,[3,4,5,6,7,9,10,12],list(enumerate('H V fine asym detail paint black diag'.split())),None)
pool(1,[0,1,2,8,3,4,5],list(zip(range(8,15),'tl tr tb tg th tv tf'.split())),5*cos(0,1,.55)-2*cos(16,1,3.5))
pool(2,[0,1,2,8,3,4,5],list(zip(range(15,22),'cl cr cb cg ch cv cf'.split())),4*cos(0,1,3.65)+3*cos(16,1,3.5))
pool(3,[0,1,2,8,3,4,5],list(zip(range(22,29),'bl br bb bg bh bv bf'.split())),7*cos(0,1,6.6))
# Signed, softly clipped primitive evidence. All scales in normalized [-1,1] input units.
X={};SCALE=32768.
def feat(name,e):
 i=len(X);X[name]=reg(i,SCALE);unit(1,5*(e+one),[(i,SCALE/5)]);unit(1,5*(e-one),[(i,-SCALE/5)]);s['blocks.1.fc2.bias'][i]-=SCALE
for u in ['t','c','b']:
 feat(u+'cool',F[u+'b']*4)
 feat(u+'green',(F[u+'g']+.25*(-F[u+'r']))*6-.33*one)
 feat(u+'warm',F[u+'r']*4)
 feat(u+'light',F[u+'l']*1.8)
 feat(u+'rough',(F[u+'f']+.35*(F[u+'h']+F[u+'v'])-.18*one)*4)
feat('horiz',(F['H']-F['V'])*10)
feat('bhoriz',(F['bh']-F['bv'])*7)
feat('vert',(F['cv']-F['ch'])*7)
feat('smooth',(F['tf']+F['bf']-2*F['cf'])*(-4)) # isolated detailed subject
feat('paint',F['paint']*8-.35*one)
feat('fine',F['diag']*64)
feat('horizon',(F['tl']-F['bl'])*1.8)
feat('sil',(F['tl']+F['bl']-2*F['cl'])*1.8)
feat('sym',(F['detail']-F['asym'])*3)
feat('black',(F['black']-.09*one)*6)
feat('stripe',(F['ch']+F['bh']-F['tv']-F['bv'])*5)
feat('changec',(F['tb']+F['bb']-2*F['cb'])*2.5)
feat('warmbody',(2*F['cr']-F['tr']-F['br'])*3)
# Hierarchical contrasts: a penalty for contradicting a semantic split, not a
# class vote for each of several almost identical background cues.
idx={c:28-c for c in range(10)};g=2**17
ALL=list(range(10));vehicle=[0,1,8,9];animal=[2,3,4,5,6,7];pets=[3,5];wild=[2,4,6,7];road=[1,9];openair=[0,8];hoof=[4,7];small=[2,6]
def parse(t):
 z=0*one
 for term in t.split():
  k,w=term.split(':');z+=float(w)*(one if k=='bias' else X[k])
 return z
def votes(e,pos,neg,wt):
 # One-sided penalty and smaller positive reward, so a single striking cue doesn't override group membership
 for sign,cc in [(1,pos),(-1,neg)]:
  unit(2,sign*4*e,[(idx[c],wt*g/4*(.25 if c in cc else -1)) for c in pos+neg]);
for c,i in idx.items():
 unit(2,reg(i,g)+2*one,[(i,-g)]);s['blocks.2.fc2.bias'][i]+=2*g
 s['head.weight'][c]=reg(i,g)[:32];s['head.bias'][c]=1
votes(parse('horiz:1 fine:.8 tcool:.55 bcool:.55 tgreen:-.35 bgreen:-.35'),vehicle,animal,1.4)
votes(parse('tcool:.8 bcool:1.2 blight:.8 trough:-.9 brough:-.5 black:-.5'),openair,road,1)
votes(parse('blight:1.1 horizon:-.8 bhoriz:-.65 sil:.8 brough:-.8 smooth:.4'),[0],[8],1)
votes(parse('horizon:.75 tlight:.75 vert:.75 sil:.4 stripe:-.45 bhoriz:-.2 sym:-.2'),[9],[1],1)
# Within animals choose close-up domestic animals vs outdoor ecology.
votes(parse('tgreen:-1.1 bgreen:-1 ccool:.7 bcool:.4 vert:.65 sym:.35 fine:-.3'),pets,wild,.95)
votes(parse('clight:.65 fine:-.3 cgreen:-.6 warmbody:-.65 sym:.6 vert:-.65 black:-.5'),[3],[5],.82)
votes(parse('sil:.55 warmbody:1.25 bhoriz:-.45 horizon:.55 ccool:.5 tcool:.6 smooth:-.3'),hoof,small,.9)
votes(parse('tgreen:-1.15 tlight:.65 horizon:.55 cwarm:.65 vert:.4 trough:-.2'),[7],[4],.95)
votes(parse('bcool:.9 tcool:.95 smooth:.8 tgreen:.55 ccool:.4 brough:-.65 sil:.35'),[2],[6],.95)
print(used)
torch.save(s,'programmed.pt')
