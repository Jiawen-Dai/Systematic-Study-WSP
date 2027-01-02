import torch
from math import sqrt
s=torch.load('init_zero.pt',map_location='cpu',weights_only=True)
w1,b1,w2,b2,w3,b3,wf,bf=[s[k] for k in ('conv1.weight','conv1.bias','conv2.weight','conv2.bias','conv3.weight','conv3.bias','fc.weight','fc.bias')]
T=lambda x:torch.tensor(x,dtype=torch.float32)
P=T([[0,0,0],[0,1,0],[0,0,0]])
A=torch.ones(3,3)/9
X=T([[-1,0,1],[-2,0,2],[-1,0,1]])/4
Y=X.T.contiguous()
D=T([[-2,-1,0],[-1,0,1],[0,1,2]])/4
E=D.flip([1]); kernels=[Y,X,D,E]
spot=P-T([[0,.25,0],[.25,0,.25],[0,.25,0]])
L=T([.30,.56,.14]); C=T([-1,0,1]); G=T([-.5,1,-.5]);
def c1(i,v,k=P,b=0):w1[i]=v[:,None,None]*k;b1[i]=b
c1(0,L*.5,b=.5);c1(1,-L*.5,b=.5)
for i,v in enumerate([C,G]):
 c1(2+2*i,v);c1(3+2*i,-v)
for i,k in enumerate(kernels):
 c1(6+2*i,L,k);c1(7+2*i,-L,k)
c1(14,L,spot);c1(15,-L,spot)
def c2(i,cs,k=P,b=0):
 for j,v in cs.items():w2[i,j]+=v*k
 b2[i]+=b
# intensities, bounded achromatic and opponent evidence maps
c2(0,{0:1});c2(1,{1:1});c2(2,{2:-4},b=1);c2(3,{3:-4},b=1)
# G = green above midpoint of red and blue; blue/red compensation
c2(4,{4:6,5:-6,2:-2,3:-.8});c2(5,{3:2.5,2:-3,4:-4,5:4})
c2(6,{2:-3,3:-3,4:-4,5:-4},b=1)
c2(7,{3:3,2:-3,4:-5,5:5},b=-1)
for i,k in enumerate(kernels):
 c2(8+i,{6+2*i:1,7+2*i:1})
 c2(12+2*i,{0:1,1:-1},k);c2(13+2*i,{0:-1,1:1},k)
c2(20,{14:1,15:1})
for i,k in enumerate([T([[0,0,0],[.5,0,.5],[0,0,0]]),T([[0,.5,0],[0,0,0],[0,.5,0]])]):
 c2(21+i,{0:-1,1:-1},k,b=1)
c2(23,{1:3,0:-3},b=-.8);c2(24,{0:3,1:-3},b=-.8)
c2(25,{0:-2,1:2},spot,b=-.06);c2(26,{0:2,1:-2},spot,b=-.06)
# rectify color affinities into saturating indicators downstream (ReLU complements)
c2(27,{2:-4,3:-4,4:-4,5:-4,0:2,1:-2},b=-.45)
c2(28,{0:-2,1:2,2:-2,3:-2,4:-2,5:-2},b=0)
# Sign-coherent line segments at half resolution, averaged parallel to the tangent.
for i,k in enumerate([T([[0,0,0],[1,1,1],[0,0,0]])/3,T([[0,1,0],[0,1,0],[0,1,0]])/3]):
 c2(29+i,{6+2*i:1,7+2*i:1},k);c2(29+i,{8-2*i:-.5,9-2*i:-.5},k)
c2(31,{4:4,5:-4,2:-1,3:-.5,0:.5,1:-.5})

def feat(i,k=P):
 r=torch.zeros(32,3,3);r[i]=k;return r
I=feat
H=I(8);V=I(9);F=(H+V)*.5;FD=(I(10)+I(11))*.5
mh=I(12)+I(13);mv=I(14)+I(15);md=I(16)+I(17);me=I(18)+I(19);M=(mh+mv)*.5
U=I(0)-I(1)
def shifted(z,k):return z[:,1,1,None,None]*k
# zones indicate exact subfields delimited by padding, independently of content
haloX=I(21,T([[0,0,0],[1,1,1],[0,0,0]]));haloY=I(22,T([[0,1,0],[0,1,0],[0,1,0]]))
ft={}; cc=0
def new(name,k,b=0,zone='all'):
 global cc
 zx=zone in ('core','x');zy=zone in ('core','y');masked=k-64*(int(zx)*haloX+int(zy)*haloY)
 w3[cc]=masked;b3[cc]=b;ft[name]=(cc,2**(int(zx)+int(zy)));cc+=1
# 10 class coefficient vectors always in inference order. Scores are qualitative evidence votes.
def vote(n,co,bot=None,anchor=0):
 i,m=ft[n];a=T(co);b=T(bot) if bot is not None else a
 wf[:,4*i:4*i+2]+=a[:,None]*(.25*m);wf[:,4*i+2:4*i+4]+=b[:,None]*(.25*m)
 bf.sub_(anchor*.5*(a+b))

# Exact aperture dissection from padding. Gradient fields omit exterior rim -- the zero-padding
# of a luminance image can create large responses on a completely uniform white sky.
def group(n,k,b=0,rim=True):
 for ox,ex in [(1,'o'),(0,'i')]:
  for oy,ey in [(1,'o'),(0,'i')]:
   # halo = 1/4 where location lies in outer 1/4 on that axis
   maskx=(1 if ox else -1)*4*haloX;masky=(1 if oy else -1)*4*haloY
   p=k+16*(maskx+masky)-((0 if rim else 64)*(I(21)+I(22)))
   new(n+ex+ey,p,b-16*(ox+oy));i,_=ft[n+ex+ey];ft[n+ex+ey]=(i,4*(1 if rim else (1+ox)*(1+oy)))
row=T([[1,1,1],[-2,-2,-2],[1,1,1]])/6
line=T([[0,0,0],[1,2,1],[0,0,0]])/4
# Rectification before pooling: contrast-weighted support of foreground and its body panels.

# Aperture-restricted identity expansions. The two shifts telescope across a quadrant:
# sum_{i=0..3} L[i] - sum_{i=0..3} L[i-1] = L[3]. Same construction at the bottom.
# Thus the classifier has a full eight-row vertical layout for photometric structure.
def xchannel(n,k,b,x):
 new(n,k+16*((-1 if x else 1)*4*haloX),b-(0 if x else 16));i,_=ft[n];ft[n]=(i,2)
for a in [0,1]:
 n='l'+str(a);xchannel(n,I(0),0,a);xchannel(n+'in',I(0)-64*haloY,0,a);xchannel(n+'rim',I(0)+64*I(22),-16,a)
 xchannel(n+'dn',I(0,T([[0,1,0],[0,0,0],[0,0,0]])),0,a);xchannel(n+'up',I(0,T([[0,0,0],[0,0,0],[0,1,0]])),0,a)
group('dark',I(23)/2.2);group('flat',-4*M-4*F,1,False);group('high',5*F-2*M,0,False);group('h',3*(mh-.68*mv),0,False);group('v',3*(mv-.68*mh),0,False);group('w',-I(3),1);group('b',-I(2),1);group('ng',-I(4),1)
# Six contrast channels from previously redundant conv2 part filters: detecting changes
# in the *colour of materials*, not just brightness.
for j in (25,26,27,28,29,30,31): w2[j].zero_();b2[j]=0
for i,k in enumerate((X,Y)):
 c2(25+2*i,{2:1,3:-1},k);c2(26+2*i,{2:-1,3:1},k)
c2(29,{4:1,5:-1},-spot);c2(30,{4:-1,5:1},-spot)
c2(31,{0:2,1:-2,2:-4,3:-4,4:-4,5:-4},b=-.5)
cr=sum(I(i) for i in range(25,29))*.5
new('varc',3*cr);new('ivarc',3*cr,zone='core');new('nr',-I(5),1);new('ir',-I(5),1,'core');new('paint',I(7));new('ipaint',I(7),zone='core')
new('rot',4*(md+me-mh-mv));new('axis',4*(mh+mv-md-me));new('ff',-5*F,1);new('mf',-3.5*M,1)
new('highcontrast',3*(mh+mv),-1);new('panels',3*(mh+mv)-4*F-1.5*I(20),-.22)
new('hline',3*(shifted(mh,line)-.65*shifted(mv,line)),-.3);new('vline',3*(shifted(mv,line.T)-.65*shifted(mh,line.T)),-.3)
new('leg',3*shifted(U,row.T)-.4*mh);new('wheel',3*shifted(U,-spot)-.5*F);new('spark',I(31));new('water',-1.4*I(2)+.8*mh-2.5*mv+0.4*I(0)-F,1);new('sky',1.3*I(0)-.45*I(2)-2*M-2*F,-.16);new('pave',.75*I(6)-1.5*M-.5*(I(23)+I(24)),.15);new('grain',6*I(20)-1.4*F);new('hull',3*shifted(U,row)-.4*mv)
class Z:
 def __init__(self,v=None):self.v=torch.zeros(257) if v is None else v
 def __add__(self,b):
  if isinstance(b,Z):return Z(self.v+b.v)
  r=self.v.clone();r[-1]+=b;return Z(r)
 __radd__=__add__
 def __mul__(self,b):return Z(self.v*b)
 __rmul__=__mul__
 def __neg__(self):return self*-1
 def __sub__(self,b):return self+(-b)
 def __rsub__(self,b):return -self+b

def z(n,m='a'):
 i,k=ft[n];v=Z();v.v[4*i:4*i+4]=T({'a':[.25]*4,'t':[.5,.5,0,0],'b':[0,0,.5,.5],'d':[.5,.5,-.5,-.5]}[m])*k;return v

def proto(v,targets,w=1):
 p=T(targets);wf.add_(2*w*p[:,None]*v.v[None,:256]);bf.add_(w*(2*p*v.v[-1]-p*p))

def parts(n):return [z(n+e+('o' if i in (0,3) else 'i'),'t' if i<2 else 'b') for i in range(4) for e in ('o','i')]
def lin(v,p):
 p=torch.as_tensor(p,dtype=torch.float32);wf.add_(p[:,None]*v.v[None,:256]);bf.add_(p*v.v[-1])

def lumrows(a):
 n='l'+str(a);u,d=z(n,'t'),z(n,'b');s3=(u-z(n+'dn','t'))*4;s4=(d-z(n+'up','b'))*4;r0=z(n+'rim','t')*4;r7=z(n+'rim','b')*4;c2=z(n+'in','t')*4;c5=z(n+'in','b')*4
 return [r0,4*u-c2-r0,c2-s3,s3,s4,c5-s4,4*d-c5-r7,r7]
L0,L1=lumrows(0),lumrows(1);lu=[[a,b] for a,b in zip(L0,L1)]
def avg(a):return sum(a)*(1/len(a))

# Hierarchical expert comparisons. The terrain split and the wheel/silhouette split are
# separate: no road vehicle can lose to a ship simply for having strong generic machine edges.
def assign(v,weights):lin(v,weights)
def duel(v,pos,neg):
 a=[0.]*10
 for i in pos:a[i]=1
 for i in neg:a[i]=-1
 lin(v,a)
land=[1,9];marineair=[0,8];metal=[0,1,8,9];beasts=[2,3,4,5,6,7];graze=[4,7];pets=[3,5];small=[2,6]
h,v,f,t,d,w,b=map(parts,('h','v','flat','high','dark','w','b'));g=[1-x for x in parts('ng')];c=[x-y for x,y in zip(w,b)]
cen=lambda q:avg([q[3],q[5]]);bg=lambda q:avg([q[i] for i in (0,1,2,4,6,7)]);ends=lambda q:avg([q[i] for i in (0,1,6,7)]);flank=lambda q:avg(q[::2]);up=lambda q:avg(q[:2]);bt=lambda q:avg(q[-2:]);mid=lambda q:avg(q[2:6]);r=[avg(pair) for pair in lu];green=avg(g);red=1-z('nr');blue=avg(b);warm=avg(w);backg=ends(g);luma=avg(r)
# 0. Objects made of metal versus animals. Photometry, edge angularity and vegetation are
# independent tests. Pair terms with rivals to cancel generic high texture or high contrast.
color=.65*(ends(b)-.76*ends(w)+.18)+.45*(blue-.70*warm+.13)-.7*(green-.12)+.65*z('ipaint')+.28*(z('spark')-red)+.45*(luma-.45)
rot=z('rot')-z('axis');straight=z('hline')+z('vline');mach=.65*(rot-.54*(avg(h)+avg(v)))+1.3*(z('panels')-avg(t)*.60)+.85*(z('ff')-z('mf'))+.72*(avg(h)-avg(v))+.45*(z('varc')-.45*avg(t))
shadow=(r[0]-r[6])*.5+(r[7]-r[5])*.6
root=color+mach+.9*shadow
# 1. Flight/water versus on-road. Water and sky need support at the OUTER EDGE;
# a blue hood does not count. Road offers a gray flat bottom, black wheels one band above it,
# and usually detailed scenery surrounding the top of the chassis.
road=.85*(bt(f)-up(f))+.75*(bt(g)-up(g))+.58*(z('pave','b')-z('pave','t'))+.6*(avg(d[4:6])-bt(d))+1.15*(r[7]-r[5])+.58*(avg(v[2:6])-avg(v[:2]))+.55*(z('wheel','b')-z('wheel','t'))+.48*(z('ivarc')-z('varc'))+.7*(z('ipaint')-z('paint'))
openair=.8*(ends(b)-cen(b))+.82*(bt(b)-.20)+.4*(z('sky','t')-.14)+.65*(up(f)-avg(f[2:6]))+.6*(r[0]-r[3])+.50*(bt(f)-mid(f))-.35*(avg(v)-avg(h))
# 2. Sibling-only splits. Aircraft are oblique objects against empty backgrounds; hulls interrupt
# a bright sky / darker water column. Cars have a hood reflection and a low windshield, trucks
# have tall bright panels plus upright edges in the upper visual field.
ship=.9*(avg(h)-avg(v))+.65*(z('hline')-z('vline'))+.65*(bt(h)-up(h))+.82*(up(f)-bt(f))+.8*(r[0]-r[7])+.85*(L1[4]-L1[2])+.4*(z('water','b')-z('water','t'))
truck=.78*(z('vline','t')-z('hline','t'))+.6*(avg(v[:4])-avg(h[:4]))+.6*(z('sky','t')-.10)+.55*(r[0]-r[7])+.82*(L1[2]-L1[3])+.95*(L1[2]-L0[2])+.75*(r[0]-r[2])+.62*(bt(d)-up(d))+.5*(avg(f[2:4])-avg(f[4:6]))
duel(root,metal,beasts);duel(.67*(openair-road),marineair,land);duel(.65*ship,[8],[0]);duel(.7*truck,[9],[1])
# 3. Animals have three habitat/shape roles, compared as siblings. A strength shared by all
# six animal species cancels, not six unrelated additive bonuses.
chest=avg(L1[3:7])-avg(L0[3:7]);body=mid(f)-ends(f);central=cen(t)-bg(t)
field=1.55*(bt(g)-.65*red-.05)+1.05*(flank(g)-cen(g))+.8*(L0[4]-L1[4])+.6*(bt(v)-bt(h))+.5*(z('sky','t')-z('sky','b'))+.72*(z('leg','b')-z('leg','t'))
pet=.85*chest+.6*(avg(L1[4:7])-avg(L1[:3]))+.65*(red-green)+.55*(.4-avg(c))+.7*(body+.07)+.60*(z('mf')-z('ff'))
smallscene=.9*central+.8*(avg(c)-.26)+.72*(up(f)-mid(f))+.68*(bt(t)-up(t))-.55*(L1[1]-L1[4])+.6*(green-.65*red)
# derive 3-way centered logits (within-group constant removed).
shared=(field+pet+smallscene)*(-1/3)
for x,cl in [(field,graze),(pet,pets),(smallscene,small)]:duel(.8*(x+shared),cl,[])
horse=1.25*(cen(c)-flank(c))+.95*(z('sky','t')-z('sky','b'))+.78*(L0[0]-L0[2])+.85*(L0[7]-L1[4])+.7*(z('panels')-.60*avg(t))+.7*(.6*red-green+.04)+.55*(avg(v[4:6])-avg(h[4:6]))
dog=1.10*(L1[1]-L0[1])+.9*(L1[2]-L1[3])+.82*(cen(c)-.20)+.6*(bt(g)-up(g))-.6*(r[7]-r[5])+.5*(z('wheel','t')-z('wheel','b'))
bird=1.15*(ends(f)-avg(f[2:6]))+.65*(avg(f)-.26)-.82*(avg(c)-.28)+.8*(r[0]-r[6])+.85*(L0[4]-L1[4])+.72*central+.40*(luma-.46)
duel(.78*horse,[7],[4]);duel(.72*dog,[5],[3]);duel(.73*bird,[2],[6])
torch.save(s,'programmed.pt')
