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
new('blue',-I(2),1);new('ochre',-I(3),1);new('leaf',-I(4),1);new('red',-I(5),1);new('gray',I(6));new('paint',I(7));new('white',I(27));new('black',I(28));new('light',I(0));new('dark',I(23));new('shine',I(24))
new('iblue',-I(2),1,'core');new('iwarm',-I(3),1,'core');new('ileaf',-I(4),1,'core');new('ilight',I(0),zone='core');new('igray',I(6),zone='core');new('idark',I(23),zone='core')
# indicators of flat sky / flat medium gray pavement / grassy texture / fur
new('azure',1.0*I(0)-.65*I(2)-2.5*M-.6*I(5),.12)
new('slate',.8*I(6)-1.6*M-.5*(I(23)+I(24)),.1)
new('tangrass',1.3*I(4)+.4*F-.6*I(5));new('rust',I(5)-.6*I(23)-1.3*I(7),zone='core')
# Rectilinearity / coherent edge vs roughness
new('hor',3.0*(mh-.75*mv));new('vert',3.0*(mv-.75*mh));new('diag',2.8*(md-.75*me));new('diag2',2.8*(me-.75*md));new('axis',4*(mh+mv-md-me));new('offaxis',4*(md+me-mh-mv))
new('streakh',4*shifted(I(29),T([[0,0,0],[1,1,1],[0,0,0]])/3)-1.2*V);new('streakv',4*shifted(I(30),T([[0,1,0],[0,1,0],[0,1,0]])/3)-1.2*H)
new('fine',5*F-2.5*M);new('mid',2.5*M-2.5*F);new('grain',8*I(20)-2*F);new('smooth',-4*M-3*F,1);new('ismooth',-4*M-3*F,1,'core');new('ifine',5*F-2.5*M,zone='core');new('texture',3*F);new('itex',3*F,zone='core');new('coarse',2*M)
# bar, spot, paired eye/nose, low-resolution wheel/leg detectors; backgrounds cancel
row=T([[1,1,1],[-2,-2,-2],[1,1,1]])/6
new('hull',3*shifted(U,row)-.3*mv);new('roof',-3*shifted(U,row)-.3*mv);new('leg',3*shifted(U,row.T)-.3*mh);new('post',-3*shifted(U,row.T)-.3*mh)
new('wheel',3*shifted(U,-spot)-I(26)-.4*F);new('eyes',3*shifted(U,T([[-1,2,-1],[1,1,1],[0,-3,0]])/4)-1.0*I(29),zone='core');new('speck',3*(I(25)+I(26))-1.4*M);new('fuzz',3*(F+FD)-1.5*(mh+mv)-3*I(20));new('outline',2.0*shifted(U,Y)-.7*mv,zone='x');new('rimlight',-2.0*shifted(U,Y)-.7*mv,zone='x')

# Additional region-restricted maps for linear subtractions of bands and center/surround.
new('ylight',I(0),zone='y');new('yblue',-I(2),1,'y');new('ywarm',-I(3),1,'y');new('yleaf',-I(4),1,'y');new('ysmooth',-4*M-3*F,1,'y');new('ytex',3*F,zone='y');new('icoarse',2*M,zone='core');new('ired',-I(5),1,'core');new('iredpaint',I(7),zone='core')
new('smoothfine',-5*F,1);new('smoothmid',-3.5*M,1);new('disk',3*shifted(U,-spot)-.5*F,zone='core');new('ibody',-3*shifted(U,row.T)-.25*mh,zone='core');new('iface',3*shifted(U,T([[1,1,1],[-1,-2,-1],[0,1,0]])/4)-.25*mv,zone='core')
# Project onto physically interpretable axes, then choose the closest semantic archetype.
# Spatial coordinate codes: mean, top, bottom, or difference top minus bottom.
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
# All targets are manually specified idealized attributes on unitless scales, not obtained from sample moments.
# Signed warmth: arctic sky vs earth. Capture surround separately and contrast subject with it.
hue=lambda side:z('ochre',side)-z('blue',side)
yhue=lambda side:z('ywarm',side)-z('yblue',side)
ihue=lambda side:z('iwarm',side)-z('iblue',side)
green=lambda side:z('red',side)-z('leaf',side)
igr=lambda side:z('ired',side)-z('ileaf',side)
proto(2*hue('t')-yhue('t'),[-.38,.02,.18,.22,.37,.24,.44,.14,-.25,-.09],1.0)
proto(2*hue('b')-yhue('b'),[-.1,.04,.28,.25,.39,.26,.53,.35,-.18,.02],1.4)
proto(ihue('a'),[-.05,.08,.23,.26,.37,.42,.52,.51,.02,.11],.65)
proto(ihue('a')-hue('a'),[.15,.03,.04,.02,.03,.10,.02,.20,.10,.08],1.7)
proto(green('t'),[0,.0,.08,-.12,.25,-.1,.04,.1,0,-.05],1.6)
proto(green('b'),[-.01,-.02,.07,-.11,.28,-.1,.07,.20,.0,-.03],1.7)
proto(igr('a')-green('a'),[.0,-.06,-.03,-.02,-.06,-.06,.04,-.19,0,-.05],1.6)
proto(z('gray'),[.48,.52,.28,.47,.24,.37,.20,.25,.50,.53],.28)
proto(z('iredpaint')-z('paint'),[0,.18,.02,0,-.02,.0,-.02,.04,.0,.15],.16)
# Light fields: descriptive names reflect imagined silhouettes, bracketing sky/body/ground.
lu=lambda side:2*z('light',side)-z('ylight',side)
proto(lu('t'),[.68,.49,.50,.45,.45,.48,.37,.57,.65,.61],1.2)
proto(lu('b'),[.57,.55,.47,.47,.46,.48,.40,.49,.46,.46],.8)
proto(3*(lu('t')-lu('b')),[.35,-.15,.1,-.04,-.02,.0,-.09,.24,.57,.45],.7)
proto(4*(lu('t')-z('ilight','t')),[.55,-.05,.05,-.09,0,-.1,-.12,.18,.28,.0],.75)
proto(4*(lu('b')-z('ilight','b')),[.36,.52,.07,-.05,0,-.05,-.06,.18,.14,.31],.85)
proto(4*(z('ilight','t')-z('ilight','b')),[.02,.49,.05,0,-.04,.04,0,-.02,.32,.64],.55)
# Scene from distribution of busy vs flat patches: bokeh bird, smooth sky, road, fur, twigs, speckles.
flat=lambda side:2*z('smooth',side)-z('ysmooth',side)
proto(flat('t'),[.66,.24,.47,.28,.24,.34,.20,.32,.49,.34],.95)
proto(flat('b'),[.53,.47,.40,.28,.24,.32,.18,.29,.38,.44],.85)
proto(flat('b')-flat('t'),[-.09,.24,-.05,0,0,0,-.06,-.02,-.12,.14],.5)
proto(z('ismooth')-z('smooth'),[-.17,-.10,-.17,-.06,-.03,-.08,-.05,-.12,-.12,-.07],.55)
proto(z('itex')-z('texture'),[.22,.14,.24,.11,.04,.12,.0,.14,.13,.12],.7)
proto(2*(z('smoothmid')-z('smoothfine')),[.00,-.05,.08,.14,.23,.15,.29,.01,.02,-.07],1.)
# Direction: relative horizontal versus vertical and orthogonal vs oblique, low and high pass.
dir=lambda side:z('hor',side)-z('vert',side)
proto(dir('t'),[.05,.12,-.02,-.04,-.11,-.04,-.02,-.10,.22,-.02],1.1)
proto(dir('b'),[.08,.25,-.03,-.04,-.06,-.05,.02,-.17,.35,.18],1.6)
proto(z('streakh')-z('streakv'),[.01,.14,-.03,-.03,-.06,-.03,.01,-.09,.22,.06],1.)
# Gradients on axis-aligned contours have greater L1 energy in the rotated frame.
proto(z('offaxis')-z('axis'),[.17,.34,.12,.13,.15,.12,.11,.17,.30,.38],1.6)
proto(z('coarse')-z('texture')*.8,[.12,.23,.10,.07,.02,.1,0,.14,.14,.24],.6)
proto(z('hull','b')-z('leg','b'),[.04,.16,-.03,-.03,-.06,-.03,.01,-.14,.24,.12],.8)
proto(z('rimlight','t')-z('outline','t'),[.16,-.12,.02,.00,.0,-.03,-.04,.05,.13,-.08],.45)
proto(z('outline','b')-z('rimlight','b'),[.10,.24,.03,0,-.03,.0,.0,.07,.09,.17],.5)
# Facial vs sparse side-view parts. Defined as differences to reject overall contrast.
proto(z('eyes')-.55*z('icoarse'),[-.08,-.06,.0,.14,-.06,.12,.02,-.06,-.06,-.08],.4)
proto(z('wheel','b')-z('wheel','t'),[-.02,.10,.0,0,0,.0,-.02,.02,.02,.10],.35)
torch.save(s,'programmed.pt')
