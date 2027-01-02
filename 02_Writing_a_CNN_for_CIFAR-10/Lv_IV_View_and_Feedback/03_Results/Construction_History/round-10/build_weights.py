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
group('dark',I(23)/2.2);group('flat',-4*M-4*F,1,False);group('high',5*F-2*M,0,False);group('h',3*(mh-.68*mv),0,False);group('v',3*(mv-.68*mh),0,False);group('hue',I(2)-I(3),1);group('ng',-I(4),1)
# Six contrast channels from previously redundant conv2 part filters: detecting changes
# in the *colour of materials*, not just brightness.
for j in (25,26,27,28,29,30,31): w2[j].zero_();b2[j]=0
for i,k in enumerate((X,Y)):
 c2(25+2*i,{2:1,3:-1},k);c2(26+2*i,{2:-1,3:1},k)
# Select physical image edge rows *before* the second pool. Sending only the
# two-pixel rim through gives independent evidence of ground below the wheels.
c2(29,{0:1}); c2(29,{0:-8,1:-8},T([[0,.5,0],[0,0,0],[0,.5,0]]),b=4)
c2(30,{0:1}); c2(30,{0:-8,1:-8},T([[0,0,0],[.5,0,.5],[0,0,0]]),b=4)
c2(31,{0:2,1:-2,2:-4,3:-4,4:-4,5:-4},b=-.5)
cr=sum(I(i) for i in range(25,29))*.5
new('varc',3*cr);new('ivarc',3*cr,zone='core');new('nr',-I(5),1);new('paint',I(7));new('ipaint',I(7),zone='core')
new('angular',4*(md+me-mh-mv),24);new('ff',-5*F,1);new('mf',-3.5*M,1)
new('panels',3*(mh+mv)-4*F-1.5*I(20),-.22)
new('hline',3*(shifted(mh,line)-.65*shifted(mv,line)),-.3);new('vline',3*(shifted(mv,line.T)-.65*shifted(mh,line.T)),-.3)
new('wheel',3*shifted(U,-spot)-.5*F);new('water',-1.4*I(2)+.8*mh-2.5*mv+0.4*I(0)-F,1);new('sky',1.3*I(0)-.45*I(2)-2*M-2*F,-.16);new('pave',.75*I(6)-1.5*M-.5*(I(23)+I(24)),.15);new('ocean',-shifted(I(2),A)-.45*mv+.24*mh,.42)
# Telescoping over mirrored quadrants selects a narrow center stripe rather than
# treating the full middle half of the frame as foreground.
for nm,dx in [('ll',-1),('rr',1)]:
 k=torch.zeros(3,3);k[1,1+dx]=1;new(nm,I(0,k));new(nm+'y',I(0,k)-64*haloY)
new('lastrow',I(29));new('lastcol',I(30));new('neutral',I(6));new('silver',I(31));new('isilver',I(31),zone='core')
# Bright panel meeting a dark support. This is a transition, not absolute sky luminance.
new('panelrim',1.5*I(0,T([[0,1,0],[0,0,0],[0,0,0]]))-1.5*I(0,T([[0,0,0],[0,0,0],[0,1,0]]))+.40*I(6)-F,-.3)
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

# All ideal codes below are specified by geometry or semantic material assumptions.
# The constructor orthogonalizes correlated class directions *in this hand-designed codebook*;
# no class co-occurrences, activations, empirical means or other measured quantities enter it.
fams={};fam='shape'
def desc(val,targets,w=1):
 target=torch.as_tensor(targets,dtype=torch.float32);fams.setdefault(fam,[]).append((val,target,w))
models=[[(3.5,.85,-.8,-.45),(3.5,2,-.4,-.10)], # swept horizontal wings / central fuselage
 [(2.3,.75,-.32,-.2),(3.25,.55,.5,.32),(5.2,.95,-1,-.68)], # windshield, hood, undercarriage
 [(3.7,1.1,-.82,-.05),(4.8,1.4,-.25,-.04)], # compact perched body
 [(2.6,1.0,-.42,-.08),(4.8,1.35,.64,-.16),(6.6,1.9,.19,.22)], # ears/eyes above muzzle/chest
 [(4.1,1.15,-.60,-.15),(5.4,.9,-.28,.09),(1,2,-.05,-.32)], # head above camouflaged flank and legs
 [(2.1,1.1,.57,-.15),(4.4,.85,.82,-.24),(6.3,1.4,.57,-.14)], # broad face, light muzzle/chest
 [(3.6,.78,.7,-.35),(4.8,1.35,-.38,-.29)], # compact raised head against the flanks
 [(3.65,.85,-.94,-.4),(4.75,.6,-.46,-.29)], # long dark torso over thinner legs
 [(4.9,1.05,-.43,-.35),(3.6,.65,.22,.02)], # low hull below bright cabins
 [(3.0,1.55,.42,-.08),(5.25,.85,-.90,-.68)], # tall panel, axle band
]
# Sky/ground step is a nuisance in every scene; only retain a small portion in the shape model.
slope=[.09,.035,.025,-.02,-.065,-.025,-.025,.075,.145,.125]

patterns=[]
for j,params in enumerate(models):
 r=torch.arange(8,dtype=torch.float32);p=slope[j]*(3.5-r)[:,None]+torch.zeros(8,2)
 for cen,scale,a,b in params:p+=torch.exp(-.5*((r-cen)/scale)**2)[:,None]*T([b,a]);
 patterns.append(p*.18)
Pats=torch.stack(patterns)
for i in range(8):
 desc(5*(L1[i]-L0[i]),5*(Pats[:,i,1]-Pats[:,i,0]),.25)
 for side,Lt in enumerate([L0,L1]):
  # Spatial first differences implement prewhitening for smooth illumination nuisances.
  if i>=1:desc(6*(Lt[i]-Lt[i-1]),6*(Pats[:,i,side]-Pats[:,i-1,side]),.55)
  if i in (0,3,5,7):desc(3*(Lt[i]-avg(Lt)),3*(Pats[:,i,side]-Pats[:,:,side].mean(1)),.25)

fam='material';h,v,f,t,d=map(parts,('h','v','flat','high','dark'));g=[1-x for x in parts('ng')];c=[x-1 for x in parts('hue')]
cen=lambda q:avg([q[3],q[5]]);bg=lambda q:avg([q[i] for i in (0,1,2,4,6,7)]);ends=lambda q:avg([q[i] for i in (0,1,6,7)]);flank=lambda q:avg(q[::2]);up=lambda q:avg(q[:2]);bt=lambda q:avg(q[-2:]);mid=lambda q:avg(q[2:6]);r=[avg(pair) for pair in lu];green=avg(g);red=1-z('nr');backg=ends(g);luma=avg(r)
# Outdoor hues concern surroundings; a saturated body is interpreted using its contrast against the border.
desc(up(c),[-.30,.08,.15,.26,.43,.28,.48,.20,-.24,-.12],.82);desc(bt(c),[-.09,.09,.25,.3,.45,.33,.58,.4,-.18,.08],1.)
desc(cen(c)-bg(c),[.09,.02,.04,.04,.03,.09,.02,.19,.12,.05],.85);desc(green-.72*red,[-.01,-.04,.09,-.12,.25,-.07,.06,.13,-.01,-.04],1.4)
desc(cen(g)-flank(g),[0,-.03,.02,-.005,-.09,-.04,.04,-.16,-.01,-.02],1.5);desc(bt(g)-up(g),[-.015,-.09,0,.005,.08,.015,.05,.16,-.015,-.045],.7)
desc(z('ipaint')-z('paint'),[0,.18,.02,.01,0,.01,-.02,.05,.01,.12],.60);desc(z('sky','t'),[.33,.10,.19,.09,.12,.11,.055,.17,.28,.20],.55)
desc(z('pave','b')-z('pave','t'),[-.05,.24,.02,.01,-.015,.01,-.04,-.06,.04,.18],.8);desc(z('ocean','b'),[.14,.055,.065,.045,.04,.05,.025,.04,.19,.055],1.)
desc(luma,[.57,.49,.49,.46,.46,.48,.40,.49,.55,.51],.55)

fam='geometry';
# Use horizontal vs vertical energy as a contrast, not unconditional horizontal extents.
for ix,rows in enumerate([[.08,.12,-.055,-.055,-.09,-.045,-.025,-.08,.17,-.06],[.10,.17,-.035,-.035,-.07,-.04,.015,-.14,.27,.10]]):
 j=slice(4) if ix==0 else slice(4,8);desc(avg(h[j])-avg(v[j]),rows,1.05)
desc(z('angular')-24-.54*(avg(h)+avg(v)),[-.03,.15,-.04,-.03,-.02,-.03,-.04,.02,.12,.19],1.2)
desc(z('hline')-z('vline'),[.05,.11,-.04,-.03,-.06,-.04,.0,-.07,.18,.03],.75)
desc(z('vline','t')-.55*avg(v[:4]),[-.045,.01,-.035,-.03,.015,-.025,-.035,.025,-.015,.13],.6)
desc(z('panels')-.64*avg(t),[-.015,.14,-.05,-.04,-.11,-.055,-.12,.075,.025,.2],.9)
desc(z('mf')-z('ff'),[-.025,-.065,.04,.10,.14,.09,.15,.015,.01,-.08],1.05)
desc(z('varc')-.5*avg(t),[-.06,.14,.045,-.05,-.04,-.03,-.03,.025,-.06,.11],.55)
desc(z('ivarc')-z('varc'),[.04,.18,.14,.02,.0,.055,.0,.04,.05,.11],.5)

fam='distribution';
desc(cen(t)-bg(t),[.145,.10,.23,.075,-.055,.11,.025,.09,.035,.07],.85)
desc(cen(f)-bg(f),[-.37,-.16,-.34,-.13,.00,-.16,-.05,-.18,-.12,-.09],1.)
desc(up(f)-bt(f),[.10,-.20,.08,.02,.04,.02,.04,.06,.20,-.13],1.)
desc(ends(f),[.63,.39,.49,.29,.26,.34,.22,.34,.49,.40],.68)
desc(up(t)-bt(t),[-.035,.13,-.015,.0,.04,.00,-.09,.0,-.13,.05],.8)
desc(bt(h)-up(h),[-.025,.025,.0,-.01,.0,-.005,.045,.025,.16,.065],.7)
desc(bt(v)-up(v),[-.015,-.07,.02,-.01,.05,.00,.02,.12,-.03,-.04],.75)
desc(avg(d[4:6])-bt(d),[.015,.18,.03,-.04,.03,-.01,.045,.08,.015,.13],1.)
desc(z('wheel','b')-z('wheel','t'),[.01,.17,.0,-.025,.02,-.035,.03,.05,.03,.13],.5)
desc(z('water','b')-z('water','t'),[-.09,-.065,-.025,0,0,0,-.02,-.08,.12,-.12],.5)

# Absolute color can be misleading: use material purity and the change of paint/highlights
# from background to foreground as separate descriptive predicates.
fam='material'
desc(z('neutral'),[.52,.52,.31,.46,.23,.35,.22,.29,.50,.57],.48)
desc(z('isilver')-z('silver'),[-.05,.075,-.03,.01,-.025,.02,-.03,-.035,.025,.11],.85)
desc(z('silver','t')-z('silver','b'),[.06,-.015,.03,-.02,-.04,-.03,-.03,.065,.10,.085],.68)
# A neutral or blue sky abruptly meeting a different-colored central object differs from
# the extended sky / water continuum. Express this as signed opponent spatial contrasts.
desc(up(c)-bt(c),[-.18,.03,-.09,-.015,-.04,-.045,-.04,-.22,-.06,-.17],.58)
desc(avg([c[2],c[4]])-cen(c),[-.13,-.03,-.08,-.06,-.065,-.14,-.025,-.24,-.12,-.045],.6)
# Integrate row-end brightness and narrow center contrast with the ridges, suppressing
# the ubiquitous smooth illumination gradient (it is not a hull all by itself).
fam='shape';sy=torch.arange(8,dtype=torch.float32)-3.5;partSlope=(Pats.mean(2)*sy).sum(1)/sy.square().sum();lumSlope=sum(float(w)*d for w,d in zip(sy,r))*(1/float(sy.square().sum()))
# Orthogonally attenuate a linear vertical ramp *inside* all vertical difference tests.
entries=[];cnt=0
for i in range(8):
 entries.append(fams[fam][cnt]);cnt+=1
 for side in (0,1):
  if i>=1:
   val,p,w=fams[fam][cnt];cnt+=1;entries.append((val-2.7*lumSlope,p-2.7*partSlope,w))
  if i in (0,3,5,7):
   val,p,w=fams[fam][cnt];cnt+=1;entries.append((val-1.35*float(sy[i])*lumSlope,p-1.35*sy[i]*partSlope,w))
fams[fam]=entries
# Absolute and incremental rebound below the silhouette: ground extends outside vehicle's
# tires, while the water below a hull usually continues to the picture edge.
desc(6*(8*z('lastrow','b')-r[6]),[.08,.58,-.04,.18,.15,.04,.12,.18,-.12,.51],.55)
desc(5*(8*z('lastrow','t')-r[1]),[.06,.10,.015,-.03,-.035,-.05,-.01,.15,.12,.20],.32)
# Narrow strip via x shifts: for left and right quadrants read the appropriately mirrored
# shift towards the outside. Subtract from the unshifted sum to isolate the inside column.
def select(n,which,m):
 v=z(n,m);v.v[which:256:2]=0;return v
narrow=[]
for i in range(4):
 m='t' if i<2 else 'b';yinner=i in (1,2);all=(z('l0',m)+z('l1',m))*.5;inner=(z('l0in',m)+z('l1in',m))*.5
 rim=select('ll',1,m)+select('rr',0,m);ri=select('lly',1,m)+select('rry',0,m)
 narrow.append(((inner-ri) if yinner else (all-inner-rim+ri))*8)
whole=[(r[2*i]+r[2*i+1])*.5 for i in range(4)];inner=[(L1[2*i]+L1[2*i+1])*.5 for i in range(4)]
# Dark narrow profile of fuselage/neck or perched bird; bright snout or forehead
# over darker eye sockets; broad dark car band versus relatively flat trailer panel.
NC=T([[-.01,-.08,-.07,-.015],[.0,.025,.018,-.015],[-.025,-.095,-.12,-.03],[.02,-.04,.09,.08],[-.005,-.055,-.09,-.015],[.09,.085,.10,.065],[.02,.09,.10,.005],[-.015,-.055,-.085,-.015],[0,.015,-.01,0],[.01,.015,-.035,-.02]])
for i in range(4):desc(5*(narrow[i]-inner[i]),NC[:,i]*5,.50)
# Local exposure-conditioned shape as well as line orientation for wheels, wings & glints.
fam='geometry';desc(z('panelrim','b')-z('panelrim','t'),[-.025,.17,-.025,-.07,-.02,-.05,0,.06,.02,.19],.85)
fam='distribution';sal=[(a+b)*.5 for a,b in zip(h,v)];desc(cen(sal)-avg([sal[2],sal[4]]),[.11,.04,.21,.10,-.005,.12,.05,.09,.045,.0],.85)
desc(avg(sal[2:4])-avg(sal[4:6]),[-.025,-.13,-.025,.045,.035,.04,-.04,-.06,-.095,-.15],.65)
# Each bank has an authored scale. Row whitening is regularized at mean squared codeword
# magnitude, making weakly specified classes competitive without letting them amplify noise.
for fam,items in fams.items():
 coords=torch.stack([p for _,p,_ in items],1);weights=T([w for _,_,w in items]).sqrt();center=coords.mean(0);q=(coords-center)*weights;gram=q@q.T
 mag=gram.diag().mean();ev,VV=torch.linalg.eigh(gram);A=(VV*(ev.clamp(min=0)+mag*.85).pow(-.38))@VV.T
 dirs=A@q;dirs=dirs/(dirs.norm(dim=1,keepdim=True).square()+(mag**.24)*.30).sqrt()
 gain={'shape':1.15,'material':1.22,'geometry':.88,'distribution':1.0}[fam]
 for j,(val,_,_) in enumerate(items):lin(val-float(center[j]),gain*dirs[:,j]*weights[j]);
torch.save(s,'programmed.pt')
