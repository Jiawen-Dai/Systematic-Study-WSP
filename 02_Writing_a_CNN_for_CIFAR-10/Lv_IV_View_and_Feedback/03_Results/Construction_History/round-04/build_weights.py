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
group('l',I(0));group('k',I(23)/2.2);group('w',I(24)/2.2)
group('blur',-4*M-4*F,1,False);group('detail',5*F-2*M,0,False)
group('h',3*(mh-.72*mv),0,False);group('v',3*(mv-.72*mh),0,False)
group('blue',-I(2),1);group('earth',-I(3),1);group('ng',-I(4),1)
new('nr',-I(5),1);new('ir',-I(5),1,'core');new('paint',I(7));new('ipaint',I(7),zone='core')
new('diag1',2.8*(md-.72*me)-64*(I(21)+I(22)));new('diag2',2.8*(me-.72*md)-64*(I(21)+I(22)))
new('rot',4*(md+me-mh-mv));new('axis',4*(mh+mv-md-me));new('ff',-5*F,1);new('mf',-3.6*M,1)
new('strong',3.5*M,-1);new('istrong',3.5*M,-1,'core')
new('hline',3*(shifted(mh,line)-.7*shifted(mv,line)),-.5);new('vline',3*(shifted(mv,line.T)-.7*shifted(mh,line.T)),-.5)
new('leg',3*shifted(U,row.T)-.4*mh);new('wheel',3*shifted(U,-spot)-.5*F);new('iface',3*shifted(U,T([[-1,2,-1],[1,1,1],[0,-3,0]])/4)-.3*mv,zone='core')
new('water',-I(2)+.65*mh-1.8*mv-F,1);new('sky',1.3*I(0)-.45*I(2)-2*M-2*F,-.16);new('pave',.65*I(6)-1.5*M-.45*(I(23)+I(24)),.15)
new('grass',I(4)-.55*I(5));new('finegrain',5*I(20)-F);new('hull',3*shifted(U,row)-.4*mv);new('window',2.8*shifted(U,Y)-.6*mv,zone='x')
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
# Torso outlines, pavement and shadows: normalized contrast templates. Common exposure changes
# are nulled, so a class is selected by a pattern, not by the arbitrary energy of its codeword.
def picture(ds,rows,w):
 p=T([[int(v) for v in r] for r in rows]);p=p-p.mean(1,keepdim=True);p=p/(2.5+p.square().sum(1,keepdim=True)).sqrt();
 for i,d in enumerate(ds):lin(d,p[:,i]*w)
brightness=['88634368','55575286','55535265','55444567','43454566','34565767','44364654','88544377','99765543','88775355']
shadow=['22374832','55533952','33574744','45675644','44564643','55545444','55645565','25474834','22364664','34335853']
shine=['98836777','43485366','55545455','55445567','43454566','33565766','44364654','77545366','99765543','88775344']
picture(parts('l'),brightness,1.65);picture(parts('k'),shadow,1.1);picture(parts('w'),shine,.7)
# Contrast signatures for textured and smooth regions promote comparisons rather than whole-image smoothness.
activity=['13475731','55365921','12485831','33576755','67454666','34465655','44556665','36575744','13475764','45445932']
picture(parts('detail'),activity,.7);picture(parts('blur'),['99622299','44522189','99622699','77422455','33454433','67432455','55434344','77434665','99532555','77544277'],.30)
hr=['12485731','55466932','12375731','33466755','65454555','34465655','44556666','35585645','23587875','45477843'];vr=['12354521','54466732','12375731','34476655','56565656','34576755','44556655','35575855','24363432','56568742']
picture(parts('h'),hr,.65);picture(parts('v'),vr,.65)
# Angular similarity among intrinsically balanced contrast axes. Saturation/inhibition between families:
# score for an angle cannot be inflated by globally rich texture.
def dot(ds,rows,w):
 p=T(rows);p=p/(1+p.square().sum(1,keepdim=True)).sqrt()
 for i,d in enumerate(ds):lin(d,p[:,i]*w)
def avg(v):return sum(v)* (1./len(v))
h=parts('h');v=parts('v');he=avg(h);ve=avg(v); angl=z('rot')-z('axis');diag=(z('diag1')+z('diag2'))*.5*(64/36)
# Individual predicates with explicit rival constructs: sagittal lines vs upright, rectilinear
# vs oblique, strong vs soft contrast, broad-scale vs fine-scale structure.
geo=[avg(h[:4])-avg(v[:4]),avg(h[4:])-avg(v[4:]),angl-.5*(he+ve),z('hline')-z('vline'),(z('mf')-z('ff')),z('istrong')-z('strong'),z('strong')-.5*avg(parts('detail')),z('wheel','b')-z('wheel','t')]
dot(geo,[[1,1,-2,1,-2,2,1,0], [1,2,2,1,-2,1,2,2],[-1,-1,-2,-1,0,3,-2,0],[-1,-1,-1,-1,2,1,0,-1],[-2,-1,-1,-1,2,-2,-1,0],[-1,-1,-1,-1,1,2,-1,-1],[-1,0,-1,-1,3,-1,-2,0],[-1,-3,0,-2,0,2,1,1],[2,3,1,3,1,1,-1,0],[-2,1,3,0,-2,0,3,2]],1.15)
# Context as a secondary, uncertain cue. Nearest symbolic color code: shades in a scene, independent of exposure.
b,u,g=[parts(n) for n in ('blue','earth','ng')];c=[y-x for x,y in zip(b,u)];fg=avg([c[3],c[5]]);bg=avg([c[i] for i in (0,1,2,4,6,7)]);gr=[1-d for d in g]
proto(avg(c[:2]),[-.28,.03,.14,.2,.32,.22,.38,.10,-.23,-.1],.55);proto(avg(c[-2:]),[-.14,.05,.19,.23,.36,.25,.48,.32,-.19,.02],.65)
proto(fg-bg,[.13,.04,.04,.03,.04,.10,.02,.21,.11,.05],.65)
proto(avg(gr)-(1-z('nr')),[0,-.02,.09,-.10,.27,-.08,.10,.17,0,-.03],.90)
proto(avg([gr[3],gr[5]])-avg(gr),[.0,-.03,.01,-.01,-.08,-.04,.03,-.12,-.01,-.03],1.)
proto(z('ipaint')-z('paint'),[0,.18,.02,0,-.02,0,-.02,.03,.0,.12],.4)
proto(z('sky','t')-z('sky','b'),[.07,-.07,-.01,-.03,-.03,-.02,-.04,.14,.20,.14],.65)
proto(z('water','b')-z('water','t'),[-.03,-.08,-.02,0,0,0,0,-.08,.14,-.14],.45)
proto(z('pave','b')-z('pave','t'),[.01,.27,-.02,0,0,0,-.02,-.04,.01,.18],.72)
proto(avg(parts('l')),[.58,.48,.5,.46,.45,.48,.39,.48,.55,.5],.72)
proto(z('iface')-.4*z('istrong'),[.12,.12,.15,.32,.12,.31,.21,.13,.11,.14],.45)
torch.save(s,'programmed.pt')
