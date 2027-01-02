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
for h,(off,disp,out) in enumerate([(0,0,22),(0,1,5),(16,0,6),(16,1,21)]):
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
  att(0,2,h,1,D[23]/P);s['blocks.0.proj.weight'][14,8*h+1]=P
# GELU basis for color, shape, textures, placed on scratch lanes
slots={'h':4,'v':20,'fine':12,'dark':14,'bright':25,'sat':27,'paint':29,'sym':30,'sal':28,'grass':10,'diag':7,'corner':24,'wheels':8,'gray':26,'pigm':8,'earth':7,'sky':26,'line':6,'colline':22,'align':24}
feat={k:D[i]/M for k,i in slots.items()};feat.update(l=L,gr=U,gb=Y)
unit=0
def local(expr,outs,gain=18):
 global unit
 layer(0,'fc1',unit,expr*gain)
 for k,v in outs.items():s['blocks.0.fc2.weight'][slots[k],unit]+=M*v/gain
 unit+=1
def absolute(expr,outs,gain=22):local(expr,outs,gain);local(-expr,outs,gain)
dy=(D[5]-D[22])/P;dx=(D[21]-D[6])/P;hy=D[7]/P;hx=D[23]/P
absolute(dy,{'h':.49,'line':.68});absolute(dx,{'v':.49,'colline':.68});absolute(hy,{'h':.51,'align':-1.414});absolute(hx,{'v':.51,'align':-1.414})
for i,w in [(8,.23),(24,.23),(10,.15),(26,.15),(28,.24)]:absolute(D[i]/P,{'fine':w},38)
absolute(hy+hx,{'align':1});absolute(hy-hx,{'align':1})
local(-L-.3*one,{'dark':1});local(L-.28*one,{'bright':1})
absolute(U,{'sat':.5,'pigm':3.125},45);absolute(Y,{'sat':.5,'pigm':3.125},45);local(-U-.27*one,{'paint':1});local(-Y-.20*one,{'paint':.75});local(U-.22*one,{'paint':.7});local(U+.38*Y-.045*one,{'grass':1})
absolute(D[29]/P,{'line':.32},38);absolute(D[14]/P,{'colline':.32},38);absolute(D[22]/P-L,{'sal':.75});absolute(U-D[30]/P,{'sal':.62});absolute(Y-D[25]/P,{'sal':.55})
rowproj=lambda t:sin(t*tilt)*axis(0,1)[0]+cos(t*tilt)*axis(0,1)[1]
for e in [U,-U,Y,-Y]:local(e-.16*one,{'pigm':-3.125},45)
for e,nm,t in [(Y-.073*(L+one),'earth',.12),(-Y-.24*U+.19*L+.012*one,'sky',.14)]:
 local(e,{nm:1/t},46);local(e-t*one,{nm:-1/t},46)
assert unit<=56

feat['tex']=(feat['h']+feat['v'])/2
feat['aspect']=mid(0)-mid(16);feat['yc']=cos(3.5*tilt)*axis(0,1)[0]-sin(3.5*tilt)*axis(0,1)[1];feat['central']=mid(0)+mid(16)
# The two subsequent blocks form regional evidence branches. Compile each
# affine combination of the regional attention values straight into its own
# residual coordinate, keeping the fine local measurements for the next block.
sp1=[('a','h v fine bright align paint line colline',0*one),('t','l gr gb tex sky grass pigm earth',4.8*rowproj(.25)),('b','l gr gb tex fine grass sky pigm',6.5*rowproj(6.6)),('c','l gr gb tex align sat pigm earth',6.8*rowproj(3.7)+3.5*mid(16))]
def pool(n,spec):
 F={}
 for h,(region,keys,score) in enumerate(spec):
  att(n,0,h,0,sqrt(8)*one);att(n,1,h,0,score)
  for j,k in enumerate(keys.split()):
   att(n,2,h,j,feat[k]);F[region+k]=E(8*h+j)
 return F
keep=[2,3,18,19,4,20,12,9,11,13,14,28,27]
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
 # Shared bounded conjunctions provide alternate scene regimes, rather than
 # requiring all examples of a class to share a single appearance.
 def motif(terms,threshold,co):
  nonlocal idx
  e=-threshold*one
  for i,w in terms:e=e+w*D[lanes[i]]/G
  for off,sg in [(0,1),(1.25,-1)]:
   layer(n,'fc1',idx,3.5*(e-off*one))
   for j,out in enumerate(clanes):s[base+'fc2.weight'][out,idx]=sg*H*co[j]/(3.5*1.25)
   idx+=1
 if n==1:
  # smooth blue pale scenes; leafy dull backgrounds; dark yellow-green closeups
  motif([(0,-.75),(9,-.55),(5,.35)],.40,[.8,-.2,.16,-.1,0,0,-.36,-.2,.18,-.15])
  motif([(1,.65),(3,.7),(13,-.18)],.32,[0,-.2,.26,-.23,.73,-.18,.12,.03,0,-.15])
  motif([(0,.75),(5,-.65),(13,.35)],.68,[-.2,0,.03,-.26,.04,-.20,.91,0,0,-.3])
  # Bright top and horizontal contours over a cooler lower region -> ship;
  # well defined body against neutral road -> a road vehicle.
  motif([(6,.65),(4,-.40),(8,.36),(2,-.26)],.62,[0,.02,-.24,0,0,0,0,-.1,.93,.05])
  motif([(2,-.64),(15,.52),(12,.27),(7,.22)],.60,[-.15,.55,-.24,-.18,0,0,0,-.1,-.10,.48])
 if n==2:
  # Shade in the wheel band and neutral pavement under a pigmented body
  motif([(0,.72),(5,-.65),(4,.28)],.40,[-.25,.85,-.25,-.1,0,0,-.24,-.05,-.32,.26])
  # Green pasture and a chestnut contrasting body
  motif([(3,.77),(13,-.38),(2,.3)],.34,[-.15,-.2,.05,-.22,.12,.05,-.12,.85,-.25,0])
  # compact feathered central subject vs a full-frame textured closeup
  motif([(12,.68),(9,.49),(8,-.42),(10,-.23)],.20,[.28,0,.78,-.05,-.23,.02,-.21,0,0,-.18])
  # tabby/gray central fur and golden/red central fur
  motif([(4,-.55),(9,.55),(2,-.20),(10,-.27)],.25,[0,-.1,.02,.70,0,.10,0,-.2,0,-.26])
  motif([(2,.30),(13,-.50),(1,-.48),(10,-.20)],.43,[0,-.2,0,.02,0,.77,-.22,.03,0,-.2])
 if reset:
  for j,out in enumerate(clanes):
   layer(n,'fc1',idx,40*one-D[out]/H);s[base+'fc2.weight'][out,idx]=H
   intercept[j]-=40;idx+=1
 for j,out in enumerate(clanes):s[base+'fc2.bias'][out]=H*intercept[j]
 assert idx<=56
F=pool(1,sp1)
st=[]
def desc(z,center,scale,w,co):st.append((z-center*one,scale,w,co))
gb=(F['tgb']+F['bgb']+F['cgb'])/3; gr=(F['tgr']+F['bgr']+F['cgr'])/3; avgL=(F['tl']+F['bl']+F['cl'])/3
desc(.70*gb+.12*(.52*F['tearth']+.48*F['cearth']-.34*one),.04,.116,1.23,[-.9,-.35,.16,.2,.75,.35,1.12,.45,-.80,-.30])
desc(gr,-.04,.10,.73,[.3,-.42,.40,-.37,.65,-.42,.0,-.12,.25,-.34])
desc(F['bgrass']+.071*(F['bpigm']-.55*one),.045,.078,.92,[-.59,-.52,.30,-.38,.99,.04,.32,.78,-.60,-.55])
desc(F['tgrass']+.038*(F['tpigm']-.55*one),.045,.082,.65,[-.50,-.08,.49,-.24,.76,-.02,.37,-.06,-.54,-.22])
desc(.70*(F['bgb']-F['tgb'])+.14*(F['tsky']-F['bsky']),.028,.127,.69,[-.05,-.06,-.12,-.12,.10,-.08,-.14,.75,-.34,.16])
desc(avgL,-.065,.28,.95,[.67,.03,-.08,-.13,-.10,.01,-.64,.00,.46,.15])
desc(F['tl']-F['bl'],.09,.38,.83,[-.17,.02,-.23,-.13,-.14,-.2,-.24,.35,.69,.40])
desc((F['bl']+F['tl'])/2-F['cl'],.02,.24,.60,[.22,.72,-.20,-.28,.0,-.38,-.14,.32,.05,.03])
desc(.60*(F['ah']-F['av'])+.40*(F['aline']-F['acolline']),.010,.052,1.09,[.22,.83,-.32,-.44,-.28,-.35,-.31,-.14,.90,.38])
desc(F['afine'],.065,.038,.70,[-.81,.04,-.12,.32,.34,.30,.32,-.02,-.67,.12])
desc(F['ctex']-(F['btex']+F['ttex'])/2,.035,.09,.82,[.72,.59,.34,.12,-.38,.24,-.42,.13,-.12,-.18])
desc(F['ttex']-F['btex'],-.004,.10,.64,[-.06,.70,-.04,.0,.14,-.07,.13,-.53,-.58,.16])
desc(F['apaint'],.023,.044,.73,[-.36,.72,-.08,-.21,-.42,-.16,-.1,-.21,-.26,.78])
desc(F['csat'],.135,.11,.55,[-.43,.12,.26,-.45,.15,-.18,.85,.31,-.45,.14])
desc(F['abright'],.072,.067,.50,[.58,.19,-.22,-.10,-.52,.28,-.65,-.06,.5,.60])
desc(F['aline']+F['acolline']-.58*(F['ah']+F['av'])+.34*F['aalign']+.56*F['calign'],-.003,.054,.83,[.03,.43,-.42,-.41,-.34,-.44,-.39,-.22,.37,1.03])
desc(F['bfine']-.45*F['btex']+.09*(F['bpigm']-.53*one),.008,.05,.43,[-.44,-.50,.04,.26,.60,.26,.49,.14,-.32,-.46])
compilebranch(1,st,free,[.4,.13,.49,.18,.49,.24,.18,.29,-.57,-.48],True)
# New side, center, seam and ground pools capture contrasts unavailable to
# a global color histogram. They consult the untouched local lanes.
sp2=[('s','l gr gb sal tex fine sat dark',-2.8*mid(16)-.9*mid(0)-1.8*feat['sal']-2.6*feat['tex']),('m','l gr gb aspect central fine sat yc',1.7*mid(0)+1.65*mid(16)+3.2*feat['sal']+2.3*feat['tex']),('u','l gr gb sal h v dark sat',15*rowproj(5.15)+1.9*mid(16)),('e','l gr gb sal h v dark sat',19*rowproj(7.0)-1.3*mid(16))]
F=pool(2,sp2);st=[]
desc(.52*F['el']+.48*F['ml']-F['ul'],.02,.22,1.03,[-.51,.99,-.15,-.04,-.08,-.22,-.12,.27,-.16,.58])
desc(F['sl']-F['ml'],.03,.33,.68,[.18,.32,-.05,-.20,.20,-.32,-.13,.46,-.15,-.16])
desc(F['mgb'],.07,.16,.42,[-.6,-.26,.12,.08,.36,.45,.86,.44,-.64,-.33])
desc(F['egr']-F['mgr'],.015,.135,.67,[.00,.02,-.06,-.07,.31,.09,-.18,.76,.04,.12])
desc(F['msat']-.3*F['ssat'],.102,.111,.81,[-.47,.16,.13,-.64,.12,.08,.70,.26,-.47,.18])
desc(F['esat'],.128,.121,.68,[-.03,-.71,.22,-.08,.48,.18,.79,.43,.02,-.68])
desc(F['egb'],.06,.16,.64,[-.66,-.22,.08,.0,.58,.08,.87,.60,-1.,-.25])
desc(F['eh']-F['ev'],.0,.07,.55,[.13,.39,-.14,-.28,-.24,-.31,-.26,-.17,.89,.27])
desc(F['sfine']-.43*F['stex'],.004,.043,.56,[-.55,.0,.11,.12,.66,.04,.26,.08,-.54,.14])
desc(F['mfine']-F['sfine'],.014,.048,.50,[.12,-.19,.20,.54,-.42,.36,-.32,.01,.05,-.45])
desc(F['maspect'],.003,.085,1.02,[.59,.74,-.10,-.49,-.23,-.56,-.29,-.06,.61,.14])
desc(F['myc'],.018,.21,.48,[-.02,.36,-.38,-.16,-.10,-.28,-.09,.12,.07,.22])
desc(F['mcentral'],1.63,.11,.43,[.03,-.02,.43,-.07,-.05,.08,-.3,.18,-.17,-.43])
desc(F['mgr']-.4*F['sgr']+.30*(F['mgb']-F['sgb']),-.032,.13,.72,[.09,-.30,.09,-.10,-.03,-.28,.47,-.57,.16,-.36])
desc(F['mfine'],.078,.05,.38,[-.58,-.14,.04,.49,.16,.32,.13,-.06,-.40,.0])
compilebranch(2,st,[i for i in range(32) if i not in clanes+[a,b]],[0.]*10,False)
for j,i in enumerate(clanes):s['head.weight'][j]=D[i][:32]/H*.76
assert all(torch.isfinite(v).all() for v in s.values());torch.save(s,'programmed.pt')
