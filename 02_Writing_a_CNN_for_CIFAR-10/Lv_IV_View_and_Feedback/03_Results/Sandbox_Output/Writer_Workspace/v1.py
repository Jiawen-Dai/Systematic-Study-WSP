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
# Palette. Complements for green and red due to hinge cap. Red and ochre related but distinct.
vote('blue',[2,0,.6,-.3,-.7,-.5,-.6,-.3,1.8,.6],[1.3,.3,.3,-.2,-1,-.4,-1,-.8,2,.2],.24)
vote('ochre',[-1.1,-.2,0,.4,.6,.7,.9,.8,-.9,-.2],[-1.3,-.5,.1,.5,.8,.7,1,.8,-1.4,-.3],.28)
vote('leaf',[.4,.2,-.2,.4,-1.7,.6,-.7,-.5,.7,.4],[1,.6,-.3,.6,-1.8,.4,-1.5,-1.7,1,.7],.75)
vote('red',[.55,0,.2,-.15,.25,-.5,-.55,-.6,.5,-.05],anchor=.76)
vote('gray',[.25,.55,-.1,.3,-.45,.2,-.6,-.35,.45,.7],anchor=.43)
vote('paint',[-.2,1.8,-.25,0,-.4,-.35,-.1,-.2,-.1,1.25],anchor=.06)
vote('white',[1,.25,.5,.15,-.4,.2,-.8,-.1,.45,.8],anchor=.15)
vote('black',[-.6,.7,0,.15,-.1,0,.1,-.1,-.4,.8],anchor=.16)
vote('light',[1.5,.25,.6,-.4,-.8,-.5,-1.6,-.35,.8,.9],[1.2,.3,.25,-.4,-.45,-.1,-1.1,.2,.55,-.5],.5)
vote('iblue',[-.2,.15,.1,-.05,0,-.1,-.2,0,0,.1],anchor=.22)
vote('iwarm',[-.6,-.45,.0,.35,.25,.65,1.1,1.35,-.8,-.15],anchor=.32)
vote('ileaf',[.15,.35,-.4,.35,-.3,.3,-.95,.45,.3,.2],anchor=.8)
vote('ilight',[-.6,-.4,.4,.2,.35,.35,.1,-.3,-.1,.55],anchor=.5)
vote('igray',[.2,.1,-.2,.45,-.2,.2,-.6,-.25,.25,.05],anchor=.4)
vote('azure',[1.8,-.2,1.0,-.5,-.35,-.45,-.65,-.2,1,.3],[2,-.5,.5,-.25,-.65,-.4,-.8,-.8,1.35,-.8],.12)
vote('slate',[.35,-.45,.05,.1,-.35,-.15,-.25,-.3,.25,-.05],[.35,1.8,-.45,-.1,-.45,-.3,-.4,-.5,.55,1.35],.15)
vote('tangrass',[-.1,-.2,.2,-.15,1.1,-.35,.45,.2,-.35,-.1],[-.5,-.2,.05,-.25,.9,-.25,.7,1.05,-.65,-.35],.18)
vote('rust',[-.15,.05,0,.1,.25,.45,.55,.6,-.25,.05],anchor=.22)
# Balance orientation cues against one another; isotropic or mixed angles favor natural objects.
vote('hor',[.65,.8,-.6,-.6,-.55,-.65,-.35,-.3,1.1,.65],[.4,1.1,-.5,-.7,-.65,-.6,-.3,-.55,1.4,.65],.2)
vote('vert',[-.55,.0,-.15,-.1,.55,-.15,.05,.55,-.65,1.65],anchor=.2)
for n in ('diag','diag2'):vote(n,[.35,-.3,.35,.15,.05,.2,.2,.2,-.45,-.5],anchor=.2)
vote('axis',[-.3,1.3,-.35,-.25,-.35,-.25,-.4,-.25,.4,1.6],anchor=.09)
vote('offaxis',[.55,-.7,.45,.25,.15,.35,.4,.3,-.45,-.7],anchor=.15)
vote('streakh',[.25,1.3,-.55,-.5,-.45,-.4,-.35,-.35,1.35,.8],anchor=.16)
vote('streakv',[-.4,.1,-.2,-.15,.25,-.15,-.25,.4,-.25,1.55],anchor=.12)
vote('fine',[-.75,-.1,-.15,.55,1.3,.3,1.1,.4,-.55,-.2],anchor=.2)
vote('grain',[-.65,.1,-.2,.65,.85,.25,1.2,.15,-.35,0],anchor=.13)
vote('smooth',[1.5,-.15,.8,-.25,-.55,.1,-.65,.05,.55,.0],[1.1,.8,.7,-.1,-.55,.15,-.8,-.4,.5,.45],.32)
vote('ismooth',[-.15,-.3,.35,-.15,-.3,.35,-.55,.3,-.3,-.05],anchor=.26)
vote('ifine',[-.3,-.25,-.15,.7,.2,.55,.6,-.25,-.25,-.25],anchor=.20)
vote('texture',[-.35,.1,-.45,.3,.7,0,.35,.2,-.3,.35],anchor=.32)
vote('coarse',[-.15,.5,-.4,.05,-.3,.15,-.35,-.05,.0,.55],anchor=.32)
vote('hull',[.7,.8,-.2,-.45,-.3,-.45,-.05,-.25,.95,.25],[.4,.9,-.25,-.5,-.4,-.45,-.05,-.2,1.25,.35],.18)
vote('roof',[.25,.6,-.15,-.15,-.3,-.15,-.1,-.05,.55,.45],anchor=.18)
vote('leg',[-.35,-.1,-.05,-.1,.2,-.1,-.05,.2,-.35,.6],[-.55,-.3,-.2,-.15,.8,-.1,-.25,1.15,-.7,.6],.18)
vote('wheel',[.15,.25,.25,.05,0,0,.1,0,.1,.2],[-.3,1.15,-.15,.15,-.3,0,.05,-.35,-.2,.75],.15)
vote('eyes',[-.45,-.25,.2,1.05,0,1.1,.5,-.05,-.4,-.4],anchor=.22)
vote('speck',[-.4,-.1,-.05,.45,.5,.25,1,-.05,-.4,-.1],anchor=.12)
vote('fuzz',[-.3,-.4,.25,1,.25,1.1,.45,.15,-.4,-.35],anchor=.12)
torch.save(s,'programmed.pt')
