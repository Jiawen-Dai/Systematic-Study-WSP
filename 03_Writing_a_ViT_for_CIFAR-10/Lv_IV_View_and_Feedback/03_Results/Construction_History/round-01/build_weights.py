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
for i in [5,8,9]:mag(p(i),12,.8)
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
feat('fine',(F['fine']-.55*(F['H']+F['V']))*8)
feat('horizon',(F['tl']-F['bl'])*1.8)
feat('sil',(F['tl']+F['bl']-2*F['cl'])*1.8)
feat('sym',(F['detail']-F['asym'])*3)
feat('black',(F['black']-.09*one)*6)
feat('stripe',(F['ch']+F['bh']-F['tv']-F['bv'])*5)
feat('changec',(F['tb']+F['bb']-2*F['cb'])*2.5)
feat('warmbody',(2*F['cr']-F['tr']-F['br'])*3)
# Paired linear scene models; positive coefficients are expected cues, negatives represent opposite evidence.
# Score maximum over distinct settings per class via one smooth two-line maximum.
scenes=[
# plane: open blue sky or overcast/tarmac
['tcool:2 bcool:2 trough:-1 brough:-1 sil:.8 horiz:.5 cgreen:-.5 paint:-.4', 'tlight:1.5 blight:1 trough:-1.5 brough:-1.5 sil:1.2 tcool:.6 bcool:.5 smooth:.5 horiz:-.3'],
# car: dark squat car or vivid paint with road
['sil:1.2 horiz:1 stripe:1.4 bgreen:-1 bcool:-.3 black:.8 smooth:.6 horizon:-.5 fine:-1', 'paint:2 stripe:1.2 bhoriz:1 bgreen:-1 warmbody:.5 smooth:.6 fine:-1'],
# bird foliage perch vs sky
['tgreen:1.1 bgreen:.8 trough:-.7 brough:-.8 warmbody:1.4 smooth:.8 vert:.6 fine:.4', 'tcool:1.2 bcool:.5 warmbody:1.5 changec:1 sil:1 vert:.5 horiz:-1 fine:.4'],
# cat: detailed face and indoor environs
['crough:1.2 fine:1.1 smooth:1 sym:1.6 tgreen:-.5 bgreen:-.5 tcool:-.6 bcool:-.6 cwarm:.3', 'fine:1 sym:1.5 crough:1 sil:.8 tlight:-.8 horiz:-.5 cwarm:.6 bcool:-.4'],
# deer: deep woodland or pasture
['tgreen:2.2 bgreen:1.4 bg_dummy:0 trough:1 brough:.7 cwarm:.7 warmbody:.6 tlight:-.5', 'bgreen:1.6 tgreen:1 trough:.8 tcool:-1 bcool:-.8 cwarm:1.3 warmbody:.7 bhoriz:-.7'],
# dog: a warm color portrait indoor or out
['cwarm:1.5 clight:.8 smooth:.8 sym:1.1 tgreen:-.6 tcool:-.6 bhoriz:-.6 fine:.3', 'clight:1.0 crough:.7 bgreen:.8 warmbody:.7 sym:.9 smooth:1.2 vert:.6'],
# frog: mottled green / earthy closeup
['cgreen:2 tcool:-1.1 bcool:-1 trough:.5 fine:.6 tlight:-.9 horizon:-.5 horiz:-.4', 'bcool:-1.4 ccool:-1.3 tcool:-1.2 fine:1.1 brough:1.2 trough:.8 tlight:-.8 warmbody:-.3'],
# horse: grassy scene with dark high body + legs
['bgreen:1.8 tlight:1.3 horizon:.7 tcool:.7 bhoriz:-1.5 warmbody:1 cwarm:.6 sil:.7', 'sil:1.3 bgreen:1 bg_dummy:0 bhoriz:-1.5 cwarm:1.2 warmbody:1.4 tlight:.8 fine:-.5'],
# ship: pale sky and blue water or many parallel ripples
['tcool:.5 bcool:2.2 tlight:.9 horizon:1.2 bhoriz:1.4 tgreen:-.6 smooth:.4', 'horiz:1.2 bhoriz:1.4 stripe:1.1 horizon:1.2 tcool:.5 bcool:1 bgreen:-.7'],
# truck: large rectilinear foreground rising into sky, neutral/pavement below
['vert:1.4 stripe:.6 tcool:1.2 bgreen:-.9 smooth:1 clight:.6 fine:-1.2 bcool:-.4', 'vert:1.3 tlight:.8 horizon:.8 paint:.8 black:1 bgreen:-1 fine:-1 sym:-.4']]
def parse(t):
 z=0*one;norm=0
 for term in t.split():
  k,w=term.split(':');w=float(w)
  if w: z+=w*X[k];norm+=w*w
 return z/(norm**.5)
for c,(a,b) in enumerate(scenes):
 a,b=parse(a),parse(b);i=28-c;g=2**17
 unit(2,b+16*one,[(i,g)]);s['blocks.2.fc2.bias'][i]-=16*g
 unit(2,6*(a-b),[(i,g/6)])
 # Read scene scores against a shared untouched reference; compensate for residual (MLP input) separately below
 s['head.weight'][c]=reg(i,g)[:32]
 # remove the skip connection's feature so only score counts
 unit(2,reg(i,g)+4*one,[(i,-g)]);s['blocks.2.fc2.bias'][i]+=4*g
 # Common logit offset sets a readable reference for intervention without affecting ranking
 s['head.bias'][c]=1
print(used)
torch.save(s,'programmed.pt')
