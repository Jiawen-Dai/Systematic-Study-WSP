import torch, math
from math import sin, cos, sqrt
s=torch.load('init_zero.pt',map_location='cpu',weights_only=True)
# Expressions below are affine parameter specifications, not activations.
torch.set_default_dtype(torch.float64)
def E(i):
 a=torch.zeros(33);a[i]=1;return a
one=E(32)
a,b=15,31
ref=(E(a)+E(b))/2
D=[E(i)-ref for i in range(32)]
A=65536.; P=10.; M=180.; G=18000.
for key,t in s.items():
 if 'norm' in key and key.endswith('weight'):t.fill_(A/4)
s['patch.bias'][1::2]=-1
s['patch.bias'][a]+=A;s['patch.bias'][b]-=A
lum=[.30,.56,.14]
def patch(i,ch,k):
 s['patch.weight'][i]=P*torch.tensor(ch)[:,None,None]*torch.tensor(k)[None]/16
flat=[[1]*4]*4
patch(9,lum,flat);patch(11,[-1,1,0],flat);patch(13,[0,1,-1],flat)
L,U,Y=[D[i]/P for i in [9,11,13]] # green-red, green-blue
for i,j,k in [(7,0,[-2,-2,2,2]),(23,1,[-2,-2,2,2]),(8,0,[2,-2,-2,2]),(24,1,[2,-2,-2,2]),(10,0,[2,-2,2,-2]),(26,1,[2,-2,2,-2])]:
 patch(i,lum,[[k[(y,x)[j]] for x in range(4)] for y in range(4)])
patch(28,lum,[[2 if ((x<2)==(y<2)) else -2 for x in range(4)] for y in range(4)])
def layer(n,key,i,expr):
 base='blocks.%d.%s'%(n,key)
 s[base+'.weight'][i]=expr[:32];s[base+'.bias'][i]=expr[32]
def att(n,qkv,h,j,expr):layer(n,'qkv',qkv*32+8*h+j,expr)
# All positional cosines were centered using patch.bias at initialization.
def axis(o,freq):return D[o+freq*2], D[o+freq*2+1]+one
for h,(dy,dx,mir,slot) in enumerate([(1,0,False,5),(0,1,False,21),(0,0,False,6)]):
 for ax,(off,disp) in enumerate(((0,dy),(16,dx))):
  for f,w in enumerate([1.,10**-.5]):
   if h==2 and ax==1:continue
   ss,cc=axis(off,f);sgn=-1 if (mir and ax==1) else 1;theta=(7 if sgn==-1 else disp)*w
   for j,qu,ke in [(0,ss*(sgn*cos(theta))+cc*sin(theta),ss),(1,cc*cos(theta)-ss*(sgn*sin(theta)),cc)]:
    u=4*ax+2*f+j;att(0,0,h,u,qu*(4 if f==0 else 7));att(0,1,h,u,ke*(4 if f==0 else 7))
 att(0,2,h,0,(D[7]/P if h==2 else L));s['blocks.0.proj.weight'][slot,8*h]=P
# A mostly-peripheral reference luminance, for segmentation contrast.
tilt=10**-.5
mid=lambda o:sin(3.5*tilt)*axis(o,1)[0]+cos(3.5*tilt)*axis(o,1)[1]
att(0,0,3,0,one*sqrt(8));att(0,1,3,0,-2*(mid(0)+mid(16)));att(0,2,3,0,L);s['blocks.0.proj.weight'][22,24]=P
# GELU basis for color, shape, textures, placed on scratch lanes
slots={'h':4,'v':20,'fine':12,'dark':14,'bright':25,'sat':27,'paint':29,'sym':30,'sal':28,'grass':10,'diag':7,'corner':24,'wheels':8,'gray':26,'line':6}
feat={k:D[i]/M for k,i in slots.items()};feat.update(l=L,gr=U,gb=Y)
unit=0
def local(expr,outs,gain=18):
 global unit
 layer(0,'fc1',unit,expr*gain)
 for k,v in outs.items():s['blocks.0.fc2.weight'][slots[k],unit]+=M*v/gain
 unit+=1
def absolute(expr,outs,gain=22):local(expr,outs,gain);local(-expr,outs,gain)
dy=D[5]/P-L;dx=D[21]/P-L;hy=D[7]/P;hx=D[23]/P
absolute(dy,{'h':.64});absolute(dx,{'v':.64});absolute(hy,{'h':.36,'corner':.5});absolute(hx,{'v':.36,'corner':.5})
for i,w in [(8,.23),(24,.23),(10,.15),(26,.15),(28,.24)]:absolute(D[i]/P,{'fine':w},38)
absolute(hy+hx,{'diag':.5,'corner':-.25});absolute(hy-hx,{'diag':-.5,'corner':-.25})
local(-L-.3*one,{'dark':1});local(L-.28*one,{'bright':1})
absolute(U,{'sat':.5});absolute(Y,{'sat':.5});local(-U-.27*one,{'paint':1});local(-Y-.20*one,{'paint':.75});local(U-.22*one,{'paint':.7});local(U+.38*Y-.045*one,{'grass':1})
absolute(D[6]/P,{'line':1},38);absolute(D[22]/P-L,{'sal':1})
rowproj=lambda t:sin(t*tilt)*axis(0,1)[0]+cos(t*tilt)*axis(0,1)[1]
local(-L-.15*one+3.8*(rowproj(4.9)-one),{'wheels':1})
# Fix known constant baseline on scratch (ch 5 & 21 were cos at .1 rad)
# Second attention reduces the local feature bank into regional summaries.
spec=[('a',['h','v','fine','bright','dark','paint','line','corner'],0*one),('t',['l','gr','gb','tex','fine','grass','sal'],4.8*rowproj(.25)),('b',['l','gr','gb','tex','fine','grass','wheels'],6.5*rowproj(6.6)),('c',['l','gr','gb','tex','sal','sat','dark','diag'],6.8*rowproj(3.7)+3.5*mid(16))]
feat['tex']=.5*(feat['h']+feat['v'])
raw={};alloc=[i for i in range(32) if i not in (a,b)]
for h,(region,keys,score) in enumerate(spec):
 att(1,0,h,0,sqrt(8)*one);att(1,1,h,0,score)
 for j,k in enumerate(keys):
  att(1,2,h,j,feat[k]);i=alloc[len(raw)];s['blocks.1.proj.weight'][i,8*h+j]=G
  raw[region+k]=D[i]/G
F=raw
# Class evidence uses shared bounded measurements. Each hand chosen class
# coefficient is a displacement in units of a feature's natural range.
log=[torch.zeros(33) for _ in range(10)]
idx=0
# accumulate logits on top of the pooled summary with following FFN; use
# constant anchor rescaling before doing it so class readout is near linear.
# Each hinge in layer 1 is written into class lanes, later subtract linear leakage.
H=3500.; classlane=[0,1,2,3,4,5,6,7,8,9]
hinges=[]
def descriptor(z,center,scale,weight,coef,cap=1.65):
 global idx
 z=(z-center*one)/scale
 for j,m in enumerate(coef):log[j]+=weight*(m*z-.5*m*m*one)
 if cap:
  for sign in (1,-1):hinges.append((sign*z-cap*one,[-sign*weight*c for c in coef]))
def ds(key,center,scale,w,co,cap=1.65):descriptor(F[key],center,scale,w,co,cap)
gb=(F['tgb']+F['bgb']+F['cgb'])/3
gr=(F['tgr']+F['bgr']+F['cgr'])/3
avgL=(F['tl']+F['bl']+F['cl'])/3
#                                    airplane auto bird cat deer dog frog horse ship truck
descriptor(gb,.055,.14,1.05,[-.85,-.33,.20,.21,.75,.32,1.15,.5,-.85,-.35])
descriptor(gr,-.04,.10,.8,[.3,-.42,.5,-.37,.6,-.46,.0,-.12,.28,-.34])
ds('bgb',.06,.15,.65,[-.62,-.33,.08,.0,.68,.08,1.,.72,-1.12,-.23])
ds('bgrass',.051,.072,.80,[-.65,-.55,.35,-.4,.87,.12,.56,.85,-.61,-.54])
ds('tgrass',.05,.08,.55,[-.50,-.16,.56,-.22,.8,.04,.64,.08,-.52,-.17])
descriptor(F['bgb']-F['tgb'],.018,.137,.70,[-.05,.04,-.1,-.2,.16,-.1,-.14,.69,-.28,.18])
descriptor(avgL,-.055,.28,.64,[.62,.03,-.14,-.18,-.2,.0,-.60,.03,.46,.15])
descriptor(F['tl']-F['bl'],.09,.38,.80,[-.17,.02,-.22,-.13,-.14,-.12,-.2,.35,.71,.40])
descriptor((F['bl']+F['tl'])/2-F['cl'],.02,.24,.94,[.22,.72,-.20,-.45,.0,-.38,-.14,.32,.05,.1])
descriptor(F['cfine'] if 'cfine' in F else F['afine']-.38*tex if 'tex' in locals() else F['afine']-.19*(F['ah']+F['av']),0,.037,.55,[-.50,-.45,.05,.63,.45,.08,.30,-.08,-.51,-.50])
tex=(F['ah']+F['av'])/2
descriptor(tex,.163,.065,.55,[-.7,.30,-.28,.03,.03,.09,.06,.15,-.42,.50])
descriptor(F['ah']-F['av'],.008,.065,1.03,[.22,.83,-.32,-.44,-.28,-.40,-.31,-.14,.9,.38])
ds('afine',.068,.038,.62,[-.81,.04,-.12,.30,.36,.32,.32,-.02,-.67,.12])
descriptor(F['ctex']-(F['btex']+F['ttex'])/2,.035,.09,1.0,[.75,.66,.46,.04,-.46,.27,-.53,.10,-.12,-.22])
descriptor(F['ttex']-F['btex'],-.004,.10,.62,[-.02,.63,-.04,.0,.17,-.07,.13,-.51,-.61,.22])
ds('apaint',.023,.044,.72,[-.36,.72,-.10,-.21,-.52,-.16,-.1,-.21,-.26,.78])
ds('csat',.135,.11,.65,[-.43,.15,.26,-.48,.15,-.18,.85,.33,-.45,.14])
ds('abright',.070,.065,.46,[.58,.19,-.22,-.13,-.55,.28,-.65,-.06,.5,.60])
descriptor(F['bfine']-.45*F['btex'],0,.036,.86,[-.44,-.63,.04,.23,.68,.25,.52,.14,-.32,-.46])
descriptor(F['cgr']-(F['bgr']+F['tgr'])/2,-.017,.10,.63,[.05,-.40,-.01,.13,-.09,.03,.4,-.48,.27,-.22])
descriptor(F['aline']-.32*F['ah'],0,.035,1.12,[.29,.83,-.33,-.44,-.45,-.42,-.36,-.18,.76,.46])
descriptor(F['bwheels']-.52*F['adark']+.13*F['bl'],.004,.057,1.23,[-.36,1.04,-.2,-.11,-.09,-.05,-.17,.25,-.49,.53])
# program smooth clip tails in second block and exact affine part via GELU(x)-GELU(-x)
# Use block 1 FFN to add clipping contributions into class lanes. Third block
# cannot reread those summaries safely, so perform all linear terms here too.
# Combine affine parts with one nearly-linear shifted GELU per class.
classbias=[-.27,.24,.48,-.50,.17,.50,.39,.26,-.25,.13]
for e,co in hinges:
 layer(1,'fc1',idx,e*3)
 for j,c in enumerate(co):s['blocks.1.fc2.weight'][classlane[j],idx]=H*c/3
 idx+=1
for j in range(10):
 i=classlane[j]; e=log[j]-D[i]/H
 layer(1,'fc1',idx,e+.0*one+80*one);s['blocks.1.fc2.weight'][i,idx]=H;s['blocks.1.fc2.bias'][i]=H*(-80+classbias[j]);idx+=1
assert idx<=56
for j,i in enumerate(classlane):s['head.weight'][j]=D[i][:32]/H
assert all(torch.isfinite(v).all() for v in s.values());torch.save(s,'programmed.pt')
