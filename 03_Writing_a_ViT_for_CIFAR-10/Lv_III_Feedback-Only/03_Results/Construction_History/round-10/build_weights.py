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
tilt=10**-.5
mid=lambda o:sin(3.5*tilt)*axis(o,1)[0]+cos(3.5*tilt)*axis(o,1)[1]
# Staggered strip averages: share position along one axis, integrate across
# the orthogonal direction. Paired heads implement a macroscopic edge.
for h,(off,disp,out) in enumerate([(0,0,22),(0,1,5),(16,0,6),(16,0,21)]):
 if h==2:
  for ax,of in enumerate([0,16]):
   for f,w in enumerate([1.,tilt]):
    ss,cc=axis(of,f);sign=-1 if ax else 1;th=(7*w if ax else 0.)
    for j,qu,ke in [(0,sign*ss*cos(th)+cc*sin(th),ss),(1,cc*cos(th)-sign*ss*sin(th),cc)]:
     z=ax*4+2*f+j;att(0,0,h,z,qu*(2 if f==0 else 6));att(0,1,h,z,ke*(2 if f==0 else 6))
 else:
  for f,w in enumerate([1.,tilt]):
   ss,cc=axis(off,f);theta=disp*w
   for j,qu,ke in [(0,ss*cos(theta)+cc*sin(theta),ss),(1,cc*cos(theta)-ss*sin(theta),cc)]:
    u=2*f+j;att(0,0,h,u,qu*4.7);att(0,1,h,u,ke*4.7)
  # broad rather than entirely uniform integration, avoiding wrap at offsets
  for j,cc in enumerate(axis(16-off,1)):
   att(0,0,h,4+j,cc*2.5);att(0,1,h,4+j,cc*2.5)
 att(0,2,h,0,L);s['blocks.0.proj.weight'][out,8*h]=P
 if h==0:
  for j,ch,slot in [(1,U,30),(2,Y,25),(3,D[7]/P,29)]:
   att(0,2,h,j,ch);s['blocks.0.proj.weight'][slot,8*h+j]=P
 if h==2:
  att(0,2,h,1,U);s['blocks.0.proj.weight'][27,8*h+1]=P
 if h==3:
  att(0,2,h,1,D[23]/P);s['blocks.0.proj.weight'][14,8*h+1]=P
# GELU basis for color, shape, textures, placed on scratch lanes
slots={'h':4,'v':20,'fine':12,'dark':14,'bright':25,'sat':27,'paint':29,'sym':30,'sal':28,'grass':10,'diag':7,'corner':24,'wheels':8,'gray':26,'dye':30,'horizon':26,'deck':8,'symdiff':7,'line':6,'colline':22,'align':24}
feat={k:D[i]/M for k,i in slots.items()};feat.update(l=L,gr=U,gb=Y)
unit=0
def local(expr,outs,gain=18):
 global unit
 layer(0,'fc1',unit,expr*gain)
 for k,v in outs.items():s['blocks.0.fc2.weight'][slots[k],unit]+=M*v/gain
 unit+=1
def absolute(expr,outs,gain=22):local(expr,outs,gain);local(-expr,outs,gain)
dy=(D[5]-D[22])/P;dx=D[21]/P-L;hy=D[7]/P;hx=D[23]/P
absolute(dy,{'h':.49,'line':.68});absolute(dx,{'h':.20,'horizon':.75});absolute(hy,{'h':.37,'align':-1.414});absolute(hx,{'v':.65,'align':-1.414})
for i,w in [(8,.23),(24,.23),(10,.15),(26,.15),(28,.24)]:absolute(D[i]/P,{'fine':w},38)
absolute(hy+hx,{'align':1});absolute(hy-hx,{'align':1})
local(-L-.3*one,{'dark':1});local(L-.28*one,{'bright':1})
absolute(U,{'sat':.5,'dye':3.0},40);absolute(Y,{'sat':.5,'dye':3.4},40)
for e,k in [(U,3.0),(-U,3.0),(Y,3.4),(-Y,3.4)]:local(e-.15*one,{'dye':-k},40)
local(-U-.60*Y-.175*one,{'paint':1.});local(-Y-.7*U-.145*one,{'paint':.67});local(U+.38*Y-.045*one,{'grass':1})
absolute(D[29]/P,{'line':.32},38);absolute(D[14]/P,{'colline':1},38);absolute(D[22]/P-L,{'sal':.75,'v':.35,'horizon':-.75});absolute(U-D[30]/P,{'sal':.62});absolute(Y-D[25]/P,{'sal':.55})
rowproj=lambda t:sin(t*tilt)*axis(0,1)[0]+cos(t*tilt)*axis(0,1)[1]
absolute(D[6]/P-L,{'symdiff':.76});absolute(D[27]/P-U,{'symdiff':.50});
local(dy+1.6*(rowproj(4.9)-one),{'deck':1},24);local(hy+2.1*(rowproj(5.15)-one),{'deck':.42},25)
local(D[27],{'sat':-1/M},1);local(-D[27],{'sat':1/M},1)
assert unit<=56

feat['tex']=(feat['h']+feat['v'])/2
feat['aspect']=mid(0)-mid(16);feat['yc']=cos(3.5*tilt)*axis(0,1)[0]-sin(3.5*tilt)*axis(0,1)[1];feat['central']=mid(0)+mid(16)
# The two subsequent blocks form regional evidence branches. Compile each
# affine combination of the regional attention values straight into its own
# residual coordinate, keeping the fine local measurements for the next block.
sp1=[('a','horizon dark fine bright align paint line colline',0*one),('t','l gr gb tex paint grass dye horizon',4.8*rowproj(.25)),('b','l gr gb tex fine grass deck dye',6.5*rowproj(6.6)),('c','l gr gb tex sal sat symdiff align',6.8*rowproj(3.7)+3.5*mid(16))]
def pool(n,spec):
 F={}
 for h,(region,keys,score) in enumerate(spec):
  att(n,0,h,0,sqrt(8)*one);att(n,1,h,0,score)
  for j,k in enumerate(keys.split()):
   att(n,2,h,j,feat[k]);F[region+k]=E(8*h+j)
 return F
keep=[2,3,18,19,4,20,12,9,11,13,28,27]
free=[i for i in range(32) if i not in keep+[a,b]]
clanes=free[:10]
H=1000.;G=1400.
def compilebranch(n,stats,lanes,prior,reset):
 assert len(stats)<=len(lanes)
 idx=0;base='blocks.%d.'%n
 intercept=torch.tensor(prior)
 for i,(e,scale,w,co) in enumerate(stats):
  # e = pooled linear statistic, with centering included as an intercept
  c=torch.tensor(co);lane=lanes[i]
  s[base+'proj.weight'][lane]=G*e[:32]/scale;s[base+'proj.bias'][lane]=G*e[32]/scale
  cap=1.8;steep=2.6
  for sg in [1,-1]:
   layer(n,'fc1',idx,(D[lane]/G+sg*cap*one)*steep)
   for j,out in enumerate(clanes):s[base+'fc2.weight'][out,idx]=sg*H*w*c[j]/steep
   idx+=1
  intercept-=w*(c*cap+.41*c*c)
 if n in (1,2):
  def gate(terms,tgt,co):
   nonlocal idx
   ex=-tgt*one
   for k,w in terms:ex+=w*D[lanes[k]]/G
   for off,sign in [(0,1),(1,-1)]:
    layer(n,'fc1',idx,3.5*(ex-off*one))
    for j,out in enumerate(clanes):s[base+'fc2.weight'][out,idx]=sign*H*co[j]/3.5
    idx+=1
  if n==1:
   # Strong central contours in a smooth scene with little sky-ground divide
   gate([(6,-.50),(10,.53),(0,-.36),(11,.14)],.43,[.66,0,.09,0,0,0,0,0,-.35,0])
  else:
   # Habitat and subject are evaluated jointly for the more heterogeneous animal classes.
   gate([(3,.6),(17,.37),(13,-.35)],.5,[0,-.17,0,0,.02,0,0,.62,0,0])
   gate([(9,.65),(8,-.52),(12,.30)],.45,[.07,0,.62,.06,0,.06,-.13,0,0,-.08])
   gate([(4,-.55),(19,.37),(13,-.22)],.55,[0,0,0,.25,0,.15,-.14,0,0,-.08])
   gate([(5,-.6),(0,.45),(7,.21)],.52,[-.05,.39,0,-.05,0,0,0,-.05,-.13,.24])
   # Camouflaged woodland subject with a muted coat; vivid warm subject
   # close to the ground. Broad portraits receive texture-dependent support.
   gate([(16,.66),(4,-.47),(8,.30)],.48,[0,-.07,.08,0,.67,0,-.10,0,0,-.08])
   gate([(2,.64),(13,.39),(12,-.25)],.82,[0,0,0,-.09,0,-.05,.42,-.08,0,0])
   gate([(14,.54),(4,-.38),(10,-.48),(16,-.29)],.55,[0,-.09,.03,.38,0,.23,-.07,0,0,-.24])
   gate([(7,.52),(6,-.29),(0,-.28),(15,.18)],.65,[0,-.13,0,0,0,0,0,0,.29,-.08])
 if reset:
  for j,out in enumerate(clanes):
   layer(n,'fc1',idx,40*one-D[out]/H);s[base+'fc2.weight'][out,idx]=H
   intercept[j]-=40;idx+=1
  # The unused descriptor coordinates are reused in the next branch. Clear
  # their global residuals to keep the two sets of measurements independent.
  for out in lanes[len(clanes):len(stats)]:
   layer(n,'fc1',idx,40*one-D[out]/G);s[base+'fc2.weight'][out,idx]=G
   s[base+'fc2.bias'][out]=-40*G;idx+=1
 for j,out in enumerate(clanes):s[base+'fc2.bias'][out]=H*intercept[j]
 assert idx<=56
F=pool(1,sp1)
st=[]
def desc(z,center,scale,w,co):st.append((z-center*one,scale,w,co))
gb=(F['tgb']+F['bgb']+F['cgb'])/3; gr=(F['tgr']+F['bgr']+F['cgr'])/3; avgL=(F['tl']+F['bl']+F['cl'])/3
desc(gb,.055,.14,1.,[-.9,-.35,.16,.2,.75,.35,1.12,.45,-.80,-.30])
desc(gr,-.04,.10,.73,[.3,-.42,.40,-.37,.65,-.42,.0,-.12,.25,-.34])
desc(F['bgrass']+.06*(F['bdye']-.52*one),.045,.078,.88,[-.59,-.52,.30,-.38,.99,.04,.32,.78,-.60,-.55])
desc(F['tgrass'],.045,.078,.62,[-.50,-.08,.51,-.24,.91,-.02,.29,-.06,-.54,-.22])
desc(F['bgb']-F['tgb'],.018,.137,.59,[-.05,-.06,-.12,-.12,.10,-.08,-.14,.75,-.34,.16])
desc(avgL,-.065,.28,.95,[.67,.03,-.08,-.13,-.10,.01,-.64,.00,.46,.15])
desc(F['tl']-F['bl'],.09,.35,.93,[-.26,-.13,-.23,-.13,-.14,-.2,-.24,.34,.76,.43])
desc((F['bl']+F['tl'])/2-F['cl']+1.70*F['bdeck'],.089,.22,.76,[.22,.72,-.20,-.28,.0,-.38,-.14,.32,.05,.03])
desc(.27*F['ahorizon']+.55*(F['aline']-F['acolline']),.025,.040,.95,[.18,.78,-.31,-.43,-.29,-.36,-.34,-.14,.93,.29])
desc(F['afine'],.065,.038,.70,[-.81,.04,-.12,.32,.34,.30,.32,-.02,-.67,.12])
desc(F['ctex']-(F['btex']+F['ttex'])/2,.035,.09,.82,[.72,.59,.34,.12,-.38,.24,-.42,.13,-.12,-.18])
desc(F['ttex']-F['btex'],-.004,.087,.83,[-.02,.81,-.04,.02,.17,-.07,.13,-.46,-.72,.13])
desc(F['apaint']-.34*F['tpaint'],.018,.044,.90,[-.36,.72,-.08,-.21,-.42,-.16,-.1,-.21,-.26,.78])
desc(F['csat'],.135,.11,.55,[-.43,.12,.26,-.45,.15,-.18,.85,.31,-.45,.14])
desc(F['abright']+.43*F['adark']-.16*avgL,.112,.069,.82,[-.28,.54,-.33,-.06,-.83,.24,-.18,-.18,.15,.61])
desc(F['aline']+.8*F['acolline']-.60*F['ctex']+.48*F['calign']+.32*F['aalign'],.031,.056,.86,[.12,.45,-.33,-.24,-.34,-.25,-.32,-.11,.38,.85])
desc(F['bfine']-.45*F['btex'],0,.04,.40,[-.44,-.50,.04,.26,.60,.26,.49,.14,-.32,-.46])
desc(F['csymdiff']-.70*F['csal'],.05,.092,.68,[-.26,-.21,.28,-.20,.13,-.23,.04,.1,-.17,.35])
compilebranch(1,st,free,[.26,.11,.49,.23,.41,.47,.18,.27,-.30,-.11],True)
# New side, center, seam and ground pools capture contrasts unavailable to
# a global color histogram. They consult the untouched local lanes.
sp2=[('s','l gr gb sal tex fine sat dark',-2.8*mid(16)-.9*mid(0)-1.8*feat['sal']-2.6*feat['tex']),('m','l gr gb aspect central fine sat yc',1.7*mid(0)+1.65*mid(16)+3.2*feat['sal']+2.3*feat['tex']),('u','l gr gb sal h v dark sat',15*rowproj(5.15)+1.9*mid(16)),('e','l gr gb sal h v dark sat',19*rowproj(7.0)-1.3*mid(16))]
F=pool(2,sp2);st=[]
desc(.56*F['el']+.44*F['ml']-F['ul'],.01,.20,1.12,[-.51,.99,-.15,-.04,-.08,-.22,-.12,.27,-.16,.58])
desc(F['sl']-F['ml'],.03,.33,.68,[.18,.32,-.05,-.20,.20,-.32,-.13,.46,-.15,-.16])
desc(F['mgb']+.26*F['sgr'],.068,.165,.60,[-.6,-.28,.14,-.03,.43,.26,.99,.47,-.64,-.33])
desc(F['egr']-F['mgr'],.015,.135,.67,[.00,.02,-.06,-.07,.31,.09,-.18,.76,.04,.12])
desc(F['msat']-.3*F['ssat'],.102,.111,.81,[-.47,.16,.13,-.64,.12,.08,.70,.26,-.47,.18])
desc(F['esat'],.128,.121,.68,[-.03,-.71,.22,-.08,.48,.18,.79,.43,.02,-.68])
desc(F['egb'],.06,.16,.64,[-.66,-.22,.08,.0,.58,.08,.87,.60,-1.,-.25])
desc(F['eh']-F['ev'],.0,.07,.55,[.13,.39,-.14,-.28,-.24,-.31,-.26,-.17,.89,.27])
desc(F['sfine']-.36*F['stex'],.008,.043,.64,[-.55,.0,-.12,.12,.74,.04,.21,.08,-.54,.14])
desc(F['mfine']-1.15*F['sfine'],.014,.054,.80,[-.08,-.12,.52,.57,-.32,.41,-.32,.01,.04,-.31])
desc(F['maspect'],.002,.072,1.15,[.59,.74,-.10,-.49,-.23,-.56,-.29,-.06,.61,.14])
desc(F['myc'],.018,.21,.48,[-.02,.36,-.38,-.16,-.10,-.28,-.09,.12,.07,.22])
desc(F['mcentral'],1.61,.09,.44,[.12,-.02,.47,-.02,-.09,.06,-.33,.18,-.17,-.34])
desc(F['mgr']-.22*F['sgr']+.15*(F['mgb']-F['sgb']),-.030,.115,.81,[.09,-.30,.21,-.16,.05,-.38,.35,-.57,.16,-.36])
desc(F['mfine'],.078,.05,.38,[-.58,-.14,.04,.49,.16,.32,.13,-.06,-.40,.0])
# The tint of the least-foreground-like tokens is independent evidence for
# a blue sky or an olive habitat, distinct from saturation of the subject.
desc(F['sgb']-.40*F['sgr'],.066,.15,.60,[-.95,-.19,.15,.15,.55,.16,.73,.30,-.58,-.24])
desc(F['sgr']+.33*F['sgb'],0,.15,.60,[-.07,-.31,.31,-.50,.78,-.21,.47,.25,-.1,-.31])
# Lighter/redder backing above a grazing animal; elongated dark strokes near
# the ground are more consistent with legs than with a horizontal hull.
desc((F['ugr']+.48*F['ugb'])-(F['sgr']+.48*F['sgb']),.002,.135,.55,[-.14,-.26,-.28,-.03,.28,-.11,.03,.67,-.23,-.18])
desc((F['uv']-F['uh'])-.44*(F['ev']-F['eh']),-.008,.065,.47,[-.17,-.45,.03,.17,.23,.24,.06,.57,-.58,.12])
desc(F['esal']-.55*(F['stex']+F['eh']),.012,.152,.55,[-.33,-.55,.16,.39,.12,.43,.30,.08,-.43,-.40])
compilebranch(2,st,[i for i in range(32) if i not in clanes+[a,b]],[0.]*10,False)
for j,i in enumerate(clanes):s['head.weight'][j]=D[i][:32]/H*.45
assert all(torch.isfinite(v).all() for v in s.values());torch.save(s,'programmed.pt')
