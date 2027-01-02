# Fixed, data-free contrast, geometry and palette circuit.
import torch, math
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
s=torch.load(root/'init_zero.pt',map_location='cpu',weights_only=True)
shapes={k:z.shape for k,z in s.items()}
for a in s.values(): a.zero_()
torch.set_num_threads(1)
# Expressions are affine coefficient rows (last entry is the linear bias).
def base(i):
 a=torch.zeros(33,dtype=torch.float64);a[i]=1;return a
one=base(32); zero=0*one
ref=31
D=[15,13,29,11,27,12,28,9,25,10,26,7,23,8,24,5,21,6,22,4,20,0,16,1,17]
P=[2,3,18,19]
assert len(set(D+P+[14,30,ref]))==32
anchor=8192.
def gain(b,l,A): s[f'blocks.{b}.norm{l}.weight'].fill_(A/4.)
def reg(i,scale=1.):return (base(i)-base(ref))/scale
def loadrow(prefix,j,w):
 s[prefix+'.weight'][j]=w[:32].float();s[prefix+'.bias'][j]=float(w[-1])
def putatt(b,h,qs,ks,vals):
 pre=f'blocks.{b}.'
 for o,ls in enumerate([qs,ks,[v for v,_ in vals]]):
  assert len(ls)<=8
  for j,w in enumerate(ls): loadrow(pre+'qkv',32*o+8*h+j,w)
 for j,(_,out) in enumerate(vals):
  for di,c in out:s[pre+'proj.weight'][di,8*h+j]+=c
class FF:
 def __init__(self,b):self.b=b;self.n=0
 def neuron(self,w):
  i=self.n; self.n+=1;assert self.n<=56
  loadrow(f'blocks.{self.b}.fc1',i,w);return i
 def connect(self,d,i,v):s[f'blocks.{self.b}.fc2.weight'][d,i]+=v
 def bias(self,d,v):s[f'blocks.{self.b}.fc2.bias'][d]+=v
 def add(self,d,terms,v=1.):
  for i,k in terms:self.connect(d,i,v*k)
 def rel(self,w,sharp=10.):return [(self.neuron(w*sharp),1./sharp)]
 def pair(self,w,sharp=10.):
  i,j=self.neuron(w*sharp),self.neuron(-w*sharp)
  return ([(i,1./sharp),(j,1./sharp)],[(i,1./sharp),(j,-1./sharp)])
# Position offsets suppressed in the content registers; four undisturbed .316-frequency coordinates.
for i in range(32):
 f=10.**(-((i%16)//2)/2); s['patch.bias'][i]=0. if i in P else -(math.sin(f*3.5) if i%2==0 else math.cos(f*3.5))
s['patch.bias'][14]+=anchor;s['patch.bias'][30]-=anchor
# Patch filter specifications in normalized RGB units: color DC, cardinal first, second and fine differences.
S=48.; lum=[.29,.57,.14]; 
for j in range(10):
 for c in range(3):
  for y in range(4):
   for x in range(4):
    pol=lambda t: 1 if t>=2 else -1
    sec=lambda t: 1 if t in (0,3) else -1
    alt=lambda t: 1 if t%2 else -1
    if j<3:v=[lum,[1,-1,0],[-.5,-.5,1]][j][c]
    else:v=2*lum[c]*[pol(x),pol(y),sec(x),sec(y),alt(x),alt(y),pol(x)*pol(y)][j-3]
    s['patch.weight'][D[j],c,y,x]=S*v/16
p=[reg(i) for i in P]; rs,rc,cs,cc=p; freq=10**(-.5)
def phase(u,v,t):return (u*math.cos(t)+v*math.sin(t),v*math.cos(t)-u*math.sin(t))
def cospos(u,v,t):return u*math.sin(t*freq)+v*math.cos(t*freq)
loc=[reg(i,S) for i in D]; Y,W,B,dx,dy,fx,fy,ax,ay,xy=loc[:10]
gain(0,1,anchor);gain(0,2,anchor)
# Four moderately local, displaced positional means. Carry perp derivative as well as luminance.
for h,(uy,ux) in enumerate([(0,-1),(0,1),(-1,0),(1,0)]):
 q=[*phase(rs,rc,freq*uy),*phase(cs,cc,freq*ux)]
 k=[z*math.sqrt(8)*(28 if (a<2)==bool(uy) else 12) for a,z in enumerate(p)]
 if ux:vals=[(Y,[(D[10],S*ux*.5)]),(dy,[(D[13],S*.5)])]
 else: vals=[(Y,[(D[11],S*uy*.5)]),(dx,[(D[12],S*.5)])]
 putatt(0,h,q,k,vals)
# Replace signed derivatives by energy channels. Signed and unsigned responses share GELUs.
f=FF(0); a=[]; lin=[]
expr=[dx,dy,fx,fy,ax,ay,xy,loc[10],loc[11],(dx+loc[12])*.5,(dy+loc[13])*.5,dx+dy,dx-dy,loc[10]+loc[11],loc[10]-loc[11]]
for e in expr:
 a0,l0=f.pair(e,30);a.append(a0);lin.append(l0)
for j in range(3,12): f.add(D[j],lin[j-3],-S)
for j,k,z in [(12,9,0),(13,10,1)]:
 f.add(D[j],lin[k],-2*S);f.add(D[j],lin[z],S)
# (H, V, fine, cardinal preference, long H, long V)
local_rules=[{1:.58,8:.42},{0:.58,7:.42},{2:.30,3:.30,4:.14,5:.14,6:.12},
 {11:.55,12:.55,0:-.55*math.sqrt(2),1:-.55*math.sqrt(2),13:.45,14:.45,7:-.45*math.sqrt(2),8:-.45*math.sqrt(2)}, {10:1.,1:-.60},{9:1.,0:-.60}]
for j,rule in enumerate(local_rules,3):
 for k,v in rule.items(): f.add(D[j],a[k],S*v)
# dark tail (only used by the next attention)
f.add(D[24],f.rel(-Y-.32*one,18),S)
# Green-yellow excess; subtract the part associated with positive blue opponent (cyan).
f.add(D[17],f.rel(-.95*W-.30*B-.025*one,22),S)
f.add(D[17],f.rel(-.86*W+.38*B-.055*one,22),-.7*S)
# Stage 1: top, base, body, and row-conditioned side palette.
H,V,F,A,CH,CV=loc[3:9]; energy=.34*(H+V)+.54*F
G=1024.; gain(1,1,anchor);gain(1,2,anchor)
rg=[reg(i,G) for i in D]; dark=loc[24];veg=loc[17]
cy=lambda y:cospos(rs,rc,y)
cx=lambda x:cospos(cs,cc,x)
for h,(vpos,xx,ids,vals) in enumerate([
 (-.35,-.75,[9,10,11,12],[Y,W,B,energy]),(7.35,-.6,[13,14,15,16],[Y,W,B,energy]),
 (3.50,2.9,[17,18,19,24],[Y,W,B,dark])]):
 key=math.sqrt(8)*((6.4 if h!=2 else 5.)*cy(vpos)+xx*cx(3.5))
 putatt(1,h,[one],[key],[(val,[(D[i],G)]) for i,val in zip(ids,vals)]+[(veg,[(D[20],G*[.29,.40,.31][h])])]+([(H-V,[(14,.5*G),(30,.5*G)])] if h==1 else []))
putatt(1,3,[rs,rc,one],[z*math.sqrt(8) for z in (10.5*rs,10.5*rc,-7.8*cx(3.5))],[(z,[(D[21+i],G)]) for i,z in enumerate([Y,W,B])])
# Measure relative foreground salience, intra-object luma variation, and positive margin darkness.
# All three margin registers are replaced; remaining palette and geometry summaries pass through.
sm=FF(1)
dl,dw,db=[sm.pair(z-rg[i],16.) for z,i in [(Y,21),(W,22),(B,23)]]
# To clear the margins reconstruct margin = local - (local - margin).
for i,z,t in [(21,Y,dl),(22,W,dw),(23,B,db)]:
 sm.add(D[i],sm.pair(z,12.)[1],-G);sm.add(D[i],t[1],G)
for pair,amp in [(dl,1.),(dw,.82),(db,.68)]:sm.add(D[21],pair[0],G*amp)
sm.add(D[22],sm.pair(Y-rg[17],18)[0],G)
# Negative luma excursions relative to lateral context, ignoring very small differences.
sm.add(D[23],[(dl[0][1][0],1/16)],G*.50)
sm.add(D[23],sm.rel(.38*rg[13]+.22*rg[17]+.40*(reg(D[21],G))-Y-.07*one,15),G*.50)
obj=rg[21]; contrast=rg[22]; low=rg[23]
# Stage 2: central gradient distribution, upper and lower silhouette, adaptive foreground palette.
# Write regional reductions into what had been local/position registers, at a larger signal scale.
# Expand the normalizer anchors at the block boundary to handle the larger statistic registers.
anchor2=420000.;sm.bias(14,anchor2-anchor);sm.bias(30,-(anchor2-anchor))
gain(2,1,anchor2);gain(2,2,anchor2)
newids=D[:9]+D[21:24]+P
BIG=32000.;new=[reg(i,BIG) for i in newids]
def vout(z,i): return (z,[(newids[i],BIG)])
putatt(2,0,[one],[math.sqrt(8)*(6.5*cy(3.55)+2.4*cx(3.5))],[vout(z,i) for i,z in enumerate((H,V,F,A,CH,CV,obj,contrast))])
# Darker tokens get mildly increased weight in underbody band. Store lower-minus-upper geometry.
putatt(2,1,[one],[math.sqrt(8)*(9.5*cy(5.42)+2.20*cx(3.5)-.85*Y)],
 [vout(obj,9),vout(Y,10),vout(H-V,11),vout(low,12)])
putatt(2,2,[one],[math.sqrt(8)*(9.0*cy(1.96)+2.65*cx(3.5))],[vout(obj,8),vout(-1.*Y,10)])
putatt(2,3,[one],[math.sqrt(8)*(3.0*cy(3.47)+2.5*cx(3.5)+1.85*obj)],
 [vout(W,13),vout(B,14),vout(Y,15)])
# Shape and palette discriminants. Coefficients are assigned from scene priors, not fitted.
end=FF(2); read=D[9:19]; LOG=80000.
lt,wt,bt,et,lb,wb,bb,eb,lc,wc,bc,vavg=rg[9:21]; dt=rg[24]
h,v,ff,axis,lh,lv,om,cont,ou,ol,belt,lowerdir,shade,ws,bs,ls=new
y=.26*lt+.27*lb+.47*lc
w=.27*wt+.28*wb+.45*wc
b=.27*bt+.28*bb+.45*bc
centerE=.34*(h+v)+.54*ff
bgE=.5*(et+eb)
wpop=(.60*wc+.40*ws)-(.48*wt+.52*wb); bpop=(.60*bc+.40*bs)-(.48*bt+.52*bb)
ysal=(.70*lc+.30*ls)-(.5*lt+.5*lb)
# A shared dispersion is attached to each contrast. For each class, the specified
# preferred cue level is mapped to an affine discriminant with a quadratic offset.
line=[zero.clone() for _ in range(10)]
cues={}; slopes={}
def cue(name,x,sd,means,wt=1.,cap=0.):
 assert len(means)==10
 pivot=sum(means)/10
 cues[name]=(x,sd,means,wt);slopes[name]=[]
 pos=neg=None
 if cap:
  pos=end.rel((x-pivot*one)/sd-cap*one,3.8);neg=end.rel((pivot*one-x)/sd-cap*one,3.8)
 for k,m in enumerate(means):
  d=(m-pivot)/sd
  slopes[name].append(wt*d/sd)
  line[k]+=wt*d*((x-pivot*one)/sd-.5*d*one)
  if cap:
   end.add(read[k],pos,-LOG*wt*d);end.add(read[k],neg,LOG*wt*d)
# Nearly decorrelated directions ('warm' removes some of the illumination tinge).
wm=[-.060,.033,-.007,.069,-.037,.071,-.008,.040,-.059,.027]
bm=[.088,-.020,-.118,-.113,-.185,-.129,-.234,-.145,.090,-.011]
cue('blue',b,.148,bm,1.0,2.45)
cue('warm',w+.34*b,.084,[a+.34*z for a,z in zip(wm,bm)],1.00,2.5)
cue('luma',y,.24,[.090,-.042,-.035,-.082,-.061,-.047,-.092,-.043,.026,-.012],.48)
cue('bluesplit',bt-bb,.145,[.105,-.035,.040,.000,.025,.008,.000,.100,-.038,.085],.90,2.65)
cue('warmsplit',(wt-wb)+.30*(bt-bb),.103,[-.020,-.034,.007,.002,.012,.009,.000,.032,-.024,-.008],.5)
cue('warmbody',wpop+.22*bpop,.097,[.031,.043,.050,.015,.086,.042,.012,.112,.024,.038],.92,2.65)
cue('bluebody',bpop,.134,[-.070,-.032,-.020,-.005,.003,-.010,-.036,-.012,-.075,-.018],.50)
cue('horizon',lt-lb,.29,[.207,.038,.077,.012,-.026,.016,-.040,.126,.318,.219],.78)
cue('lightbody',ysal,.21,[-.113,-.083,-.034,.039,.036,.053,.061,-.096,-.004,.035],.72)
# Excess green within a mixture of patches vs. evaluating greenness at the global mean.
cue('veg',vavg,.033,[.010,.022,.032,.014,.038,.023,.030,.043,.012,.018],.46)
veghi=end.rel(-.95*w-.30*b-.025*one,22); vegsub=end.rel(-.86*w+.38*b-.055*one,22)
for k in range(10):
 end.add(read[k],veghi,-LOG*slopes['veg'][k]);end.add(read[k],vegsub,.7*LOG*slopes['veg'][k])
cue('outside',bgE,.048,[.060,.105,.080,.099,.107,.100,.112,.094,.068,.085],.80,2.6)
cue('outsideTilt',et-eb,.056,[-.031,.033,-.018,-.001,-.001,-.005,-.005,-.023,-.026,.003],.75)
cue('focus',centerE-bgE,.054,[.058,.060,.047,.026,.017,.030,.018,.036,.061,.056],.56)
cue('fine',ff-.24*(h+v),.027,[-.006,-.009,.003,.005,.007,.003,.010,-.002,-.008,-.013],.70,2.7)
cue('axis',axis,.022,[.009,.026,.002,.002,.002,.002,.001,.003,.022,.035],.86,3.)
cue('direction',h-v+.35*(lh-lv),.073,[.034,.058,.004,-.004,-.006,-.008,-.001,-.002,.078,.053],.86,2.9)
cue('straight',lh+lv,.025,[.009,.018,.000,.002,-.001,.000,-.004,.005,.020,.026],.67)
cue('spread',cont,.105,[.248,.320,.240,.250,.227,.266,.221,.265,.251,.309],.68)
cue('shadow',dt+.21*lc,.055,[.048,.071,.045,.052,.041,.053,.040,.059,.054,.064],.38)
cue('isolated',om-.65*cont,.153,[.226,.292,.269,.241,.218,.271,.196,.295,.244,.283],.48)
cue('narrow',om-.5*(ol+ou),.095,[.043,.040,.053,.013,.028,.018,.027,.038,.038,.012],.65)
cue('lowbody',ol-ou,.161,[-.022,.103,-.005,-.020,.017,.011,.015,.058,.081,.036],.64)
# Underbody: subtract expected sky-to-ground trend and mean change from soft-min bias.
cue('chassis',-belt-.56*(lt-lb)-.30*cont,.165,[.000,.130,-.010,-.007,.000,-.002,-.025,.021,.087,.181],.90,2.8)
cue('baseaxis',lowerdir-.64*(h-v),.068,[.010,.045,.000,-.007,-.014,-.006,-.002,-.028,.059,.052],.57)
cue('lowdark',shade-.27*ol,.089,[-.002,.059,.004,-.008,-.003,.001,-.009,.031,.036,.081],.56)
grounddir=(reg(14,G)+reg(30,G))
cue('groundlines',grounddir,.055,[.022,.025,-.001,-.004,-.005,-.004,.002,.001,.053,.033],.64)
# Alternate contexts: use a soft maximum between the main discriminant and a shifted
# one for a second plausible appearance. Deltas below change discriminant slopes.
def variant(k,delta,cost,strength=.80):
 change=-cost*one
 for name,dm in delta.items():
  x,sd,means,wt0=cues[name]
  change+=wt0*dm*(x-(means[k]+.5*dm)*one)/(sd*sd)
 end.add(read[k],end.rel(change,2.2),strength*LOG)
variant(0,dict(blue=-.146,warm=-.026,bluesplit=.130,horizon=.10,outside=.019,bluebody=.030,direction=.014),.34) # airfield rather than sky
variant(1,dict(warm=.082,blue=-.060,warmbody=.150,bluebody=-.096,spread=.019,lightbody=.055),.62) # colored body work
variant(2,dict(blue=.195,warm=.005,outside=-.040,bluesplit=.043,warmbody=.014,bluebody=-.111,lightbody=-.115,narrow=.030),.35,.96) # bird against open sky
variant(3,dict(warm=-.056,blue=.074,focus=-.010,bluesplit=-.015,isolated=-.043,axis=.003),.45) # achromatic close-up
variant(4,dict(warm=.066,blue=.014,warmbody=-.047,bluesplit=-.010,outside=.015,isolated=-.027),.55) # brown woods rather than green pasture
variant(5,dict(warm=-.058,blue=-.039,warmbody=.078,lightbody=.090,bluesplit=.024,isolated=.032),.39) # dog outdoors
variant(6,dict(warm=.099,blue=.027,warmbody=.038,horizon=-.047,outside=.008),.48) # russet/brown rather than green frog
variant(7,dict(warm=.046,blue=.047,bluesplit=-.081,warmbody=-.016,horizon=-.061,lowdark=.011),.54) # paddock / track
variant(8,dict(blue=-.130,warm=.002,outside=.020,outsideTilt=.041,horizon=-.137,bluesplit=.071,groundlines=-.018),.52) # shore and harbor clutter
variant(9,dict(warm=.031,blue=-.043,axis=-.012,chassis=-.100,straight=-.011,direction=-.035,focus=.020,bluesplit=.022),.73) # foreshortened truck
# Context-specific motifs. Units operate on joint evidence; e.g., coherent contour plus
# dark base, or a green surround with a distinctly warm center. Not every animal is scored
# as a member of a single outdoor/indoor group.
def rule(x,contrib,sharp=2.8):
 u=end.rel(x,sharp)
 for k,value in contrib.items():end.add(read[k],u,LOG*value)
# Fine horizontal energy in blue water is more relevant to ships than the same color by itself.
rule((bb-.005*one)/.22+(grounddir-.020*one)/.064+(lt-lb-.18*one)/.59-.72*one,{8:.50,0:-.08})
# Isolated central silhouette on especially smooth pale/blue surroundings, without ripple pattern.
rule((.083*one-bgE)/.054+(om-.5*(ol+ou))/.18+(.01*one-grounddir)/.10+.45*b/.19-.84*one,{0:.51,2:.12,8:-.06})
# Low car profile: clutter above a shadowed body, then a comparatively untextured base.
rule((et-eb)/.061+(ol-ou)/.24+(shade-.27*ol)/.15-.92*one,{1:.48,9:-.09})
# Trucks: bright upper body juxtaposed against dark chassis and rectilinear sides.
rule((-belt-.56*(lt-lb)-.27*cont)/.206+ysal/.33+(axis-.009*one)/.043-.94*one,{9:.44,1:-.05})
# Vehicles can have colored paint with either warm or cool hue against a gray road.
rule((bs-bb)/.21+(axis-.009*one)/.037+(shade-.27*ol)/.16-.98*one,{1:.34,9:.27})
# Warm torso and green/yellow base; sky to turf vs. vegetation at both heights.
rule(wpop/.145-bb/.31+(bt-bb)/.224-.96*one,{7:.47,4:.07,5:.05})
rule(wpop/.129-bt/.26-wt/.19-.91*one,{4:.44,7:.12,2:.06})
# Warm, blue-poor camouflage with little subject vs side separation.
rule(-bs/.254-wpop/.17+(.39*one-om)/.23-.84*one,{6:.37,4:.06})
# Compact, distinct subject backed by softer regions, less horizontal bias than a vehicle.
rule((om-.5*(ou+ol))/.111+(centerE-bgE)/.085-(h-v)/.114-.74*one,{2:.38})
# Close textured fur / face versus a larger, well separated light subject.
rule((.238*one-(om-.65*cont))/.17+(ff-.245*(h+v))/.054+(w+.16*b)/.22-.67*one,{3:.35,6:.05})
rule(ysal/.25+wpop/.23+(.026*one-(h-v))/.13-.73*one,{5:.28})
# Exact common additive offset is immaterial. Single-GELU near-linear branch plus a
# compensating bias; classification margins of interest are far from its negative knee.
for k in range(10):
 # Remove the preexisting statistic from each designated output register.
 u=end.neuron(line[k]-reg(read[k],LOG)+48*one)
 end.connect(read[k],u,LOG);end.bias(read[k],-LOG*48)
 s['head.weight'][k,read[k]]=1./LOG;s['head.weight'][k,ref]=-1./LOG
s['norm.weight'].fill_(anchor2/4)
assert len(s)==42 and sum(a.numel() for a in s.values())==26034
for k,a in s.items():assert a.dtype==torch.float32 and a.shape==shapes[k] and torch.isfinite(a).all()
torch.save(s,root/'programmed.pt')
rebuilt=torch.load(root/'programmed.pt',weights_only=True,map_location='cpu')
assert all(torch.equal(a,rebuilt[k]) for k,a in s.items())
