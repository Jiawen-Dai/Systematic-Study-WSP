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

# Map group: outer edge columns vs center columns, in four vertical bands. Groups use
# a shared set of four exact aperture masks and different linear readouts.
def group(n,k,b=0):
 for j in ('all','y','x','core'):new(n+j,k,b,j)
group('B',-I(2),1);group('W',-I(3),1);group('nG',-I(4),1);group('nR',-I(5),1)
group('lum',I(0));group('dark',I(23)/2.2);group('bright',I(24)/2.2)
group('flat',-3.5*M-2.5*F,1);group('micro',4*F-1.8*M)
group('H',3*(mh-.70*mv));group('V',3*(mv-.70*mh));group('D',2.8*(md-.70*me));group('E',2.8*(me-.70*md))
# compact and elongated parts with central aperture, plus two band-limited texture encoders.
row=T([[1,1,1],[-2,-2,-2],[1,1,1]])/6
new('hull',3*shifted(U,row)-.35*mv);new('leg',3*shifted(U,row.T)-.35*mh);new('wheel',3*shifted(U,-spot)-.5*F);new('face',3*shifted(U,T([[-1,2,-1],[1,1,1],[0,-3,0]])/4)-.5*mv,zone='core')
new('rot',4*(md+me-mh-mv));new('axis',4*(mh+mv-md-me));new('fineflat',-5*F,1);new('midflat',-3.5*M,1);new('scale',2*M-2*F);new('speck',5*I(20)-1.2*F);new('paint',I(7));new('ipaint',I(7),zone='core')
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

# Location <-> linear expression basis: each field has four rows, flank+center.
# Reflected orientation on right-hand side optionally reads an alternate diagonal map.
def parts(n,reflect=None):
 d=[]
 def at(n,k,m):
  v=z(n+k,m)
  if reflect is not None:
   pair=z(reflect+k,m)
   for i in range(1,256,2):v.v[i],pair.v[i]=pair.v[i].clone(),v.v[i].clone()
   # v now contains the right half of the other feature.
  return v
 for i in range(4):
  m='t' if i<2 else 'b';a,y,x,c=[at(n,k,m) for k in ('all','y','x','core')]
  center=c if i in (1,2) else 2*x-c
  both=y if i in (1,2) else 2*a-y
  d.extend([2*both-center,center]);
 return d

def lin(v,p):
 p=torch.as_tensor(p,dtype=torch.float32);wf.add_(p[:,None]*v.v[None,:256]);bf.add_(p*v.v[-1])

def matrix(rows):return T([[float(c) for c in r] for r in rows])
# Each location has specified mixture of foreground & environment. Palette rows express
# rough affinities for cool, earth-toned, green, red across imagined materials.
# Order in codes: top flank & center, upper flank & center, lower flank & center, bottom flank & center.
pal={'s':(.60,.10,.04,.05), # sky
 'o':(.42,.17,.08,.08), # water, includes murky water and reflections
 'a':(.20,.25,.055,.11), # pavement
 't':(.09,.51,.34,.13), # foliage
 'g':(.08,.58,.39,.11), # grass
 'e':(.08,.64,.13,.31), # earth
 'c':(.17,.40,.08,.22), # indoor clutter
 'i':(.13,.49,.06,.28), # fur
 'j':(.10,.56,.12,.29), # hide
 'f':(.08,.59,.19,.29), # amphibian
 'b':(.17,.39,.14,.23), # feathers
 'v':(.23,.30,.045,.20), # vehicle paint
 'h':(.24,.26,.045,.14), # pale hull
 'r':(.15,.36,.13,.19), # general background
 'n':(.22,.21,.04,.10)} # neutral/industrial
# Terrain composition rather than a color model estimated from image statistics.
layout=[['sssro','sssnr','sssvn','svvnh','sovnn','vnvnh','sosgr','sosar'],
 ['trcnn','trncn','rtvvn','vvvnh','avvvn','vvvnn','aaarc','aaarc'],
 ['tsrgg','tsgrr','tgrbb','bbbbr','tgrgb','bbbbr','gtecr','gtebr'],
 ['cccir','cccir','cccir','iiiic','cicic','iiiic','cccii','cciii'],
 ['tttgr','ttsgt','ttggt','jjjtg','tggtg','jjjtg','ggteg','ggteg'],
 ['ccrtg','rccrt','ccgir','iiii c'.replace(' ',''),'ccigr','iiiic','ccegt','cciig'],
 ['etger','etgef','efegt','ffffe','efget','fffef','eeegt','efegt'],
 ['stgtr','strgt','ttggj','jjjjt','ggtgj','jjjjg','ggget','gggej'],
 ['ssron','ssron','osnhh','hhhno','oohhn','hhhno','ooora','ooorn'],
 ['ssrtn','ssrtn','rnvvt','vvvnn','ravvn','vvvnn','aaarc','aaarc']]
q=T([[[sum(pal[c][k] for c in mix)/len(mix) for k in range(4)] for mix in scene] for scene in layout]);
# Marginal smooth uninformative mass protects unusual object colors.
q=q*.82+.18*T([.22,.33,.12,.2])
B,W,G,R=[parts(n) for n in ('B','W','nG','nR')]
for i in range(8):
 for x,y,j,k,wt in [(B[i],W[i],0,1,1.3),(1-G[i],1-R[i],2,3,1.25)]:
  a,b=q[:,i,j],q[:,i,k];c=1-a-b
  lin(x,(a/c).log()*wt/8);lin(y,(b/c).log()*wt/8);bf.add_(c.log()*wt/8)
# Spatial-event likelihood. Rate patterns are word pictures in ordinal digits (1 = rare, 9 = strong).
# Normalize each class pattern across locations: global intensity/contrast by itself is not shape.
def spatial(ds,rows,wt,mix=.30):
 p=matrix(rows);p=p/p.mean(dim=1,keepdim=True);p=(1-mix)*p+mix
 for i,d in enumerate(ds):lin(d,p[:,i].log()*wt/8)
# Shadow and bright mass distributions. Black tires below brightly reflecting body, dark hull,
# darker plane silhouette against sky, animals less regular. Distinguish background from foreground.
spatial(parts('dark'),['22384632','67534933','44574644','45565655','55465445','55565555','66556555','36474644','22364654','45335843'],2.6)
spatial(parts('bright'),['98736777','54475366','55545555','54465554','56445555','55565555','54455544','68535555','88755654','78585444'],1.45)
# Explicit light *relative* to rest: signed contrast templates including bottom wheel line and central face.
lu=parts('lum');mean=sum(lu)*.125
lp=matrix(['88744567','56574377','55545555','44465555','55454555','55565555','44354444','67544555','88665444','78786444']);lp=lp-lp.mean(1,keepdim=True)
for i in range(8):proto(6*(lu[i]-mean),lp[:,i]*.28,.105)
proto(mean,[.57,.48,.49,.45,.46,.48,.39,.48,.55,.50],1.)
# Distributions of gradient events in position/angle. Horizontal, vertical, inward/outward diagonal fields.
# Log scores for a joint spatial-angle picture; straight angular priors (rigidity) handled separately.
edge=[['12475821','12354521','12476821','12475821'], # broad airplane in quiet sky
 ['44566953','54466732','44566832','44566732'], # landscape background, chassis / tires
 ['12374731','12375731','12375731','12375731'], # compact feathered subject, defocused surround
 ['34576555','34476655','34576755','34576755'], # furry face
 ['55454555','56565656','55565555','55565555'], # twigs and standing animal
 ['34465655','34576755','34576755','34576755'], # face / body
 ['44556666','44556655','44566655','44566655'], # bumps on low rounded body
 ['34485645','35575855','34565655','34565655'], # horizontal back against vertical legs
 ['23486865','24363432','23353532','23353532'], # masts, hull, water lines
 ['45477743','56558742','44545632','44545632']] # box & undercarriage
p=T([[[float(c) for c in row] for row in cl] for cl in edge]);p=p/p.mean((1,2),keepdim=True);p=.78*p+.22
for j,(n,rr) in enumerate([('H',None),('V',None),('D','E'),('E','D')]):
 for i,d in enumerate(parts(n,rr)):lin(d,p[:,j,i].log()*1.65/8)
# Background blur/central.detail: center-subtracted conditional evidence for density of texture.
spatial(parts('flat'),['99421489','43522188','99522689','66422455','43544434','67432455','54433343','77434665','88433555','76433277'],.85)
spatial(parts('micro'),['11463621','56465832','22374732','44576755','76555566','44475655','55666766','65455655','22454666','44545632'],1.2)
# Independent geometrical contrasts.
dir=lambda m:z('Hall',m)-z('Vall',m)
proto(dir('b'),[.06,.13,-.04,-.04,-.07,-.04,.0,-.13,.23,.09],1.2)
proto(z('rot')-z('axis'),[.20,.34,.16,.16,.14,.15,.14,.19,.26,.39],1.1)
proto(2*(z('midflat')-z('fineflat')),[0,-.06,.08,.14,.18,.12,.24,.02,.05,-.08],.8)
proto(z('hull','b')-z('leg','b'),[.03,.12,-.04,-.04,-.06,-.04,.0,-.13,.15,.07],.7)
proto(z('wheel','b')-z('wheel','t'),[0,.16,-.02,-.06,.0,-.06,0,.04,.02,.16],.5)
proto(z('face')-.5*z('scale'),[.11,.14,.15,.28,.12,.30,.18,.13,.12,.14],.45)
proto(z('ipaint')-z('paint'),[0,.20,.03,0,-.03,.02,-.02,.05,.0,.14],.25)
torch.save(s,'programmed.pt')
