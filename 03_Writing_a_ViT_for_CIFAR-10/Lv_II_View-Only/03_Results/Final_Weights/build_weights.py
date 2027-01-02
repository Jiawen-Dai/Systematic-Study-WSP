import torch, math
from pathlib import Path
p=Path(__file__).resolve().parent
s=torch.load(p/'init_zero.pt',map_location='cpu',weights_only=True)
torch.set_default_dtype(torch.float64)
R=[4,5,6,7,8,9,10,11,12,13,0,1,16,17,20,21,22,23,24,25,26,27,28,29,30]
ref=31; A=6e8
for i in range(3):
    for nm in ['norm1','norm2']:s[f'blocks.{i}.{nm}.weight'].fill_(A/4)
s['norm.weight'].fill_(A/4)
for i in range(32):
    j=(i%16)//2; phase=3.5*10**(-j*.5)
    bias=0 if j==1 else -(math.sin(phase) if i%2==0 else math.cos(phase))
    s['patch.bias'][i]=bias+({14:A,15:-A}.get(i,0))
S=256.; S1=8192.; S2=12288.; S3=3e6
# Affine forms used only as symbolic coefficient vectors
one=torch.zeros(33);one[-1]=1
zero=one*0
def coord(k):
    a=zero.clone(); a[k]=1;a[ref]-=1;return a
def reg(k,scale): return coord(R[k])/scale
def raw(k): return reg(k,S)
rSin,rCos=coord(2),coord(3);cSin,cCos=coord(18),coord(19)
f=10**(-.5)
def centered(cs,sn,where): return math.cos(f*where)*cs+math.sin(f*where)*sn
def put(name,i,a):
    s[name+'.weight'][i]=a[:-1];s[name+'.bias'][i]=a[-1]
def block(i,layer):return 'blocks.'+str(i)+'.'+layer
# Haar/Walsh projections, including axial band-pass and cross terms
Y=(.299,.587,.114); bands=[[1]*4,[-1,-1,1,1],[-1,1,1,-1],[-1,1,-1,1]]
patches=[(Y,0,0),((1,-1,0),0,0),((0,1,-1),0,0)]
patches += [(Y,0,j) for j in (1,2,3)]+[(Y,j,0) for j in (1,2,3)]+[(Y,y,x) for y,x in [(1,1),(2,1),(1,2),(2,2)]]
for i,(rgb,yy,xx) in enumerate(patches):
    for c in range(3):
        for y in range(4):
            for x in range(4):s['patch.weight'][R[i],c,y,x]=S*rgb[c]*bands[yy][y]*bands[xx][x]/16
# Q*K/sqrt(8)=sum of shifted single-axis von Mises kernels. No token evaluation.
def poskernel(b,h,ky,kx,dy=0,dx=0,mirror=False,keybonus=None):
    qk=block(b,'qkv'); j=8*h
    for offs,con,offset,sn,cs,mir in [(0,ky,dy,rSin,rCos,False),(2,kx,dx,cSin,cCos,mirror)]:
        a=f*(7+offset if mir else offset);sg=-1 if mir else 1
        for n,q,k in [(0,math.cos(a)*cs-sg*math.sin(a)*sn,cs),(1,math.sin(a)*cs+sg*math.cos(a)*sn,sn)]:
            put(qk,j+offs+n,math.sqrt(con)*math.sqrt(8)*q);put(qk,32+j+offs+n,math.sqrt(con)*k)
    if keybonus is not None:
        put(qk,j+4,one*math.sqrt(8));put(qk,32+j+4,keybonus)
def pooling(b,h,logscore):
    qk=block(b,'qkv');put(qk,8*h,math.sqrt(8)*one);put(qk,32+8*h,logscore)
def val(b,h,n,expr):put(block(b,'qkv'),64+8*h+n,expr)
def dest(b,h,n,dim,w):s[block(b,'proj')+'.weight'][dim,8*h+n]+=float(w)
def transfer(b,h,arr,scale):
    for n,(inp,out) in enumerate(arr):val(b,h,n,inp);dest(b,h,n,R[out],scale)
# Row, column, reflected neighborhood, and horizontal margin reference
poskernel(0,0,24,.15);transfer(0,0,[(raw(0),13),(raw(6),14),(raw(7),15)],S)
poskernel(0,1,.15,24);transfer(0,1,[(raw(0),16),(raw(3),17),(raw(4),18)],S)
poskernel(0,2,17,17,mirror=True);transfer(0,2,[(raw(0),19)],S)
poskernel(0,3,4,0,keybonus=-7.5*centered(cCos,cSin,3.5));transfer(0,3,[(raw(0),20),(raw(1),21),(raw(2),22)],S)
# Each MLP circuit is written as linear combinations of GELU gates
class Circuit:
    def __init__(self,b):self.b=b;self.n=0;self.pairs=[]
    def unit(self,a,g):
        n=self.n;assert n<56,(self.b,n);self.n+=1;put(block(self.b,'fc1'),n,a*g)
        u=torch.zeros(56);u[n]=1/g;return u
    def mag(self,a,g=180):
        p=self.unit(a,g);n=self.unit(-a,g);self.pairs.append((a,p-n));return p+n
    def clearold(self,i,sc):
        a=reg(i,sc)
        for f,v in self.pairs:
            if torch.equal(f,a):self.write(i,-v,sc);return
        self.write(i,-self.lin(a),sc,8)
    def lin(self,a):return self.unit(a+8*one,3) # remove added constant when writing
    def write(self,i,v,sc,bias=0):
        s[block(self.b,'fc2')+'.weight'][R[i]]+=sc*v.float();s[block(self.b,'fc2')+'.bias'][R[i]]+=sc*bias
c=Circuit(0)
M={i:c.mag(raw(i)) for i in range(3,13)}
Eh=M[6]+.65*M[7]; Ev=M[3]+.65*M[4]
AX=(c.mag(raw(6)+raw(3))+c.mag(raw(6)-raw(3)))/math.sqrt(2)-M[3]-M[6]
F=sum(M[i] for i in [4,5,7,8,9,10,11,12])/8
rd=c.mag(raw(0)-raw(13)); cd=c.mag(raw(0)-raw(16)); line=c.mag(raw(14))+c.mag(raw(17))+.65*(c.mag(raw(15))+c.mag(raw(18)))
asym=c.mag(raw(0)-raw(19)); fig=c.mag(raw(0)-raw(20))+.64*(c.mag(raw(1)-raw(21))+c.mag(raw(2)-raw(22)))
vivid=c.unit(raw(1)-.27*one,40)+.55*c.unit(-raw(1)-.28*one,40)+.43*c.unit(-raw(2)-.31*one,40)
green=c.unit(-.86*raw(1)+.38*raw(2)-.015*one,90)
blue=c.unit(-raw(2)-.62*raw(1)-.01*one,75)
for i,v in [(3,Eh),(4,Ev),(5,AX),(6,F),(7,rd),(8,cd),(9,line),(10,asym),(11,fig),(12,vivid),(14,green),(15,blue)]:c.write(i,v,S1)
for i in [3,4,5,6,7,8,9,10,11,12,14,15]:c.clearold(i,S)
# Second attention stage: local one-patch directional contrasts plus changes of the whole-row and whole-column signals.
poskernel(1,0,20,9.5,dy=-1.18);transfer(1,0,[(raw(0),23),(raw(13),17)],S1)
poskernel(1,1,9.5,20,dx=-1.18);transfer(1,1,[(raw(0),24),(raw(16),18)],S1)
poskernel(1,2,17,8,dy=1.28);transfer(1,2,[(raw(0),21)],S1)
poskernel(1,3,8,17,dx=1.28);transfer(1,3,[(raw(0),22)],S1)
L,W,YB=[raw(i) for i in range(3)]
def breg(i):return reg(i,S1)
eh,ev,ax,fi,rd,cd,ln,asy,fig,viv=[breg(i) for i in range(3,13)]
green=breg(14); blue=breg(15); dark=raw(20)-L
u,l,d,r=[breg(i) for i in [23,24,21,22]]
c=Circuit(1)
U=c.mag(L-u);H=c.mag(L-l)
UR=c.mag(raw(13)-breg(17));HC=c.mag(raw(16)-breg(18));
# affine copies folded into individual detector outputs; positive offset makes each copy linear.
def copyout(i,rect,expr,bias=0,scale=S2):
    c.write(i,rect+c.lin(expr),scale,bias-8.)
copyout(13,.265*(U+H),.41*(eh+ev)+.75*fi) # multiscale texture / contrast
copyout(16,.22*(U-H),.48*(cd-rd)+.5*(eh-ev)) # direction of variation
copyout(17,.47*(UR+HC)-.21*(U+H),ln-.49*(eh+ev)) # long-edge coherence excess
quiet=c.unit(one-(.59*(eh+ev)+1.05*fi)/.096,10)
c.write(18,quiet,S2)
white=c.unit(L-.23*one,24)-c.unit(L-.77*one,24)
c.write(19,white,S2)
wheel=c.unit(.36*u+.43*d+.105*(r+l)-L-.20*(L+.12*one)-.2*asy-.10*one-1.3*(one-centered(rCos,rSin,5.0)),45)
c.write(21,wheel,S2)
# Opposing-polarity strokes below a body; allow both a leg and a gap.
gate=.97*(one-centered(rCos,rSin,5.65));gap=c.unit(.5*(2*L-l-r)+.28*(d-u)-gate-.10*one,48);leg=c.unit(.49*(l+r)-.60*L-.38*u+ .19*dark-gate-.10*one,48)
c.write(22,.55*gap+.65*leg,S2)
# Second-pass axial measurement, on differences of neighboring patches
axis2=(c.mag((L-u)+(L-l))+c.mag((L-u)-(L-l)))/math.sqrt(2)-U-H
c.write(23,axis2,S2)
# Restrict vegetation response to colors on the yellow/green side of blue.
c.write(24,c.unit(-YB,100)-c.unit(green-YB,100),S2)
green=green+reg(24,S2)
# Store yellow opponent half-axis independently of sky-blueness.
c.write(7,c.unit(YB-.015*one,65),4*S2)
yellow=reg(7,4*S2)
for i,sc in [(7,S1),(13,S),(16,S),(17,S1),(18,S1),(19,S),(21,S1),(22,S1),(23,S1),(24,S1)]:c.clearold(i,sc)
# Remaining persistent descriptors are read directly from the residual.
energy=reg(13,S2);horiz=reg(16,S2);line=reg(17,S2); quiet=reg(18,S2);white=reg(19,S2);wheel=reg(21,S2);legs=reg(22,S2)
axall=.75*ax+.25*reg(23,S2)
# Four regional measurements. Only their coefficient maps are constructed here.
# centered object, full field, upper trapezoid, lower trapezoid
pooling(2,0,3.0*centered(cCos,cSin,3.5)+3.8*centered(rCos,rSin,3.55))
pooling(2,1,zero)
pooling(2,2,6.0*centered(rCos,rSin,.52)-.73*centered(cCos,cSin,3.5))
pooling(2,3,5.8*centered(rCos,rSin,6.59)-.49*centered(cCos,cSin,3.5))
byhead=[ [('cw',W),('cy',YB),('cf',fig),('cd',dark),('ce',energy),('cp',white),('ca',asy),('cg',green)], [('axis',axall),('line',line),('hor',horiz),('fine',fi),('vivid',viv),('wheel',wheel),('legs',legs)], [('tl',L),('tw',W),('ty',yellow),('tg',green),('tb',blue),('te',energy),('tq',quiet),('tf',fig)], [('bl',L),('bw',W),('by',yellow),('bg',green),('bb',blue),('be',energy),('bq',quiet),('bf',fig)] ]
outids=[i for i in range(32) if i not in [ref,14,15]]
feats={}; slots={}
for h,entries in enumerate(byhead):
    for j,(k,a) in enumerate(entries):
        val(2,h,j,a)
        key={'tl':'lightdiff','bl':'lightdiff','bw':'sidew','tw':'sidew'}.get(k,k)
        coef={'tl':1,'bl':-1,'bw':.5,'tw':.5}.get(k,1)
        if key not in slots:slots[key]=outids[len(slots)]
        dest(2,h,j,slots[key],S3*coef);feats[key]=coord(slots[key])/S3
assert len(slots)==29

# Regional features -> centered, dimensionless cues with nominal units in normalized RGB.
fv=feats
cw,cy,cf,cd,ce,cp,ca,cg=[fv[k] for k in ['cw','cy','cf','cd','ce','cp','ca','cg']]
tg,bg,ty,by,tb,bb,te,be,tf,bf,tq,bq=[fv[k] for k in ['tg','bg','ty','by','tb','bb','te','be','tf','bf','tq','bq']]
w=fv['sidew'];ext=.5*(te+be)
z={}
def cue(k,a,origin,unit):z[k]=(a-origin*one)/unit
cue('sky',tb-.16*ty,.036,.165);cue('sea',bb-.18*by,.015,.155)
cue('grass',.4*tg+.6*bg,.043,.075);cue('lawn',bg-tg,.009,.092)
cue('earth',.48*ty+.52*by,.093,.123);cue('surwarm',w,.023,.106)
cue('coat',cw-.47*w,.020,.100);cue('coatY',.80*cy+.20*cw-.29*(ty+by),.017,.117)
cue('leaf',cg-.29*(tg+bg),.010,.065)
cue('paint',fv['vivid']-.027*(tb+bb),.018,.043)
cue('white',cp,.054,.080);cue('dark',cd,.041,.192)
cue('pop',cf-.31*(tf+bf),.177,.162);cue('sym',.65*cf+.23*ce-ca,-.008,.125)
cue('axis',fv['axis'],.004,.0115);cue('line',fv['line'],-.008,.049)
cue('hor',fv['hor'],.012,.060);cue('illum',fv['lightdiff'],.063,.39)
cue('upper',tf-.52*cf,.038,.127);cue('lower',bf-.51*cf,.039,.127)
cue('wheel',fv['wheel']-.095*ce,.002,.019);cue('legs',fv['legs']-.1*be,.006,.019)
cue('quiet',.55*(.5*(tq+bq)-.36*one)/.255-.45*(ext-.138*one)/.073,0,1)
cue('clutterbelow',.47*(tq-bq)/.31+.53*(be-te)/.10,.09,1)
cue('focus',ce-ext,.037,.074);cue('fine',fv['fine']-.158*(.48*ce+.52*ext),.000,.014)
keys=list(z)
weights=[.69,.85,.84,.42,.70,.51, .65,.48,.50,.55,.39,.43,.46,.31, .80,.72,.80,.55,.34,.30,.38,.31, .85,.28,.61,.62]
# Class-specific affinity directions. Order: environment; object color/figure-ground;
# contour/layout; distribution of texture. Norm penalties compensate different selectivity.
P=[
# sky sea grass lawn earth surroundwarm | coat ochre leaf paint white dark pop symmetry | axial long horiz illum upper lower wheels legs | quiet botClutter focus fine
[1.10,.90,-.47,-.14,-.58,-.44, -.06,-.61,-.27,-.04,.04,.25,.29,.06, -.28,-.04,.00,.06,-.53,-.47,-.17,-.18, .93,-.16,.69,-.38],
[.04,-.06,-.33,-.23,-.31,-.01, .06,-.33,-.23,.53,-.19,.38,.59,.17, .53,.64,.61,-.49,-.06,-.38,.62,.00, .04,-.28,.43,-.22],
[.02,-.06,.28,-.03,.17,-.08, .07,.06,-.05,.01,-.22,.20,.02,-.22, -.39,-.39,-.28,-.08,-.27,-.15,-.09,-.12, .52,-.01,.21,-.06],
[-.15,-.19,-.34,-.12,.22,.48, .32,.31,-.28,-.12,.08,-.07,.04,.22, -.15,-.10,-.17,-.25,.10,.25,-.03,-.06, -.27,-.16,.11,.28],
[-.15,-.22,.78,.17,.54,-.13, .19,.33,.07,-.28,-.26,.19,-.39,-.19, -.22,-.45,-.16,.16,.05,.11,-.04,.22, -.42,.29,-.18,.37],
[-.13,-.15,-.06,.06,.12,.11, .21,.22,-.26,-.12,.43,-.28,.30,.37, -.20,-.18,-.26,-.12,.09,.15,.02,-.05, -.04,-.08,.11,.10],
[-.23,-.22,.28,-.08,.68,.28, .04,.52,.47,-.15,-.28,-.10,-.49,-.12, -.36,-.52,-.13,-.25,.29,.28,-.05,-.14, -.74,-.15,-.32,.66],
[-.10,-.24,.63,.54,.34,-.14, .49,.37,-.23,-.04,-.19,.49,.34,-.09, -.19,-.21,-.11,.27,.06,-.08,.00,.54, -.16,.27,-.02,.01],
[.45,.91,-.51,-.06,-.60,-.38, .06,-.38,-.26,-.03,.13,.07,.18,.17, .34,.66,.97,.56,-.30,-.34,-.18,-.16, .60,.11,.48,-.22],
[.32,-.04,-.32,-.03,-.25,-.08, .15,-.09,-.18,.48,.21,.09,.58,-.02, .81,.60,.32,.61,.21,-.17,.36,.06, .08,.24,.28,-.25],
]
assert len(keys)==len(weights) and all(len(a)==len(keys) for a in P)
coefs=[];base=[]
for a in P:
    coefs.append({k:m*wt for k,m,wt in zip(keys,a,weights)})
    base.append(sum((wt*m*(z[k]-.475*m*one) for k,m,wt in zip(keys,a,weights)),zero.clone()))
# Last MLP: base linear score + shared tail shrinkage + alternate-scene evidence.
# All class units write a score into an explicit readout channel.
c=Circuit(2);D=outids[:10];scoreScale=1.0e8
readmix=[torch.zeros(56) for _ in range(10)]; offsets=[0.]*10
for t in range(10):
    # biased GELU provides a nearly exactly linear transfer over the nominal range;
    # at very negative margins its floor is far below competitive classes.
    readmix[t]+=c.unit(base[t]+30*one,1.3);offsets[t]-=30
# Winsorize the less reliable tails (shared detectors) so one colorful patch/scene
# is not allowed to dictate every score. The linear part is retained near 0.
for k,caps in [('sky',[2.3]),('sea',[2.4]),('grass',[2.35]),('earth',[2.35]),('surwarm',[2.3,-2.3]),('coat',[2.5,-2.3]),('coatY',[-2.3,2.5]),('paint',[2.25]),('axis',[2.45,-2.45]),('line',[2.7]),('hor',[2.7,-2.6]),('fine',[2.7]),('wheel',[2.55]),('legs',[2.55])]:
    for cap in caps:
        sign=1 if cap>0 else -1
        u=c.unit(sign*(z[k]-cap*one),3.5)
        for t in range(10):readmix[t]-=.85*coefs[t][k]*sign*u
# Alternative appearances are residual experts: compare an alternate set of cue
# affinities to the default for that class, with an activation cost for the expert.
def alt(t,mu,fee=.65,gain=.81):
    a=zero.clone()
    for k,m in mu.items():
        j=keys.index(k);q=P[t][j];wt=weights[j]
        a+=wt*(m-q)*(z[k]-.5*(m+q)*one)
    readmix[t]+=gain*c.unit(a-fee*one,1.7)
alt(0,dict(sky=.12,sea=.01,earth=-.24,surwarm=-.09,coatY=-.24,axis=-.40,quiet=.62,upper=-.4,focus=.71),.77,.88)
alt(0,dict(sky=.10,sea=.16,upper=.00,lower=-.10,focus=-.05,quiet=-.12,axis=-.65,sym=.48),1.45,.64)
alt(1,dict(quiet=.98,focus=.95,upper=-.70,lower=-.70,illum=-.15,pop=1.0),.84)
alt(1,dict(surwarm=.32,paint=1.27,coat=1.15,coatY=.47),.84,.66)
alt(2,dict(sky=1.25,sea=.76,grass=-.38,earth=-.55,surwarm=-.42,quiet=1.17,focus=.65,coat=.31),1.18,.88)
alt(2,dict(grass=1.05,earth=.41,surwarm=-.31,leaf=.38,lower=-.21,quiet=.78),.86,.76)
alt(2,dict(quiet=.87,grass=-.37,earth=.49,surwarm=.44,upper=-.45,lower=-.50),.72,.75)
alt(3,dict(white=.96,earth=.06,coat=-.02,coatY=.02,quiet=.30,upper=-.11),.91)
alt(3,dict(earth=.69,surwarm=.96,coat=.62,coatY=.77,white=-.24,fine=.40),.8,.68)
alt(4,dict(grass=.04,earth=.78,surwarm=.37,coat=.31,leaf=-.03,quiet=-.37),.49,.93)
alt(4,dict(sky=.54,sea=.09,grass=-.13,earth=-.08,clutterbelow=.60,quiet=.31,dark=.58),1.06)
alt(5,dict(grass=.76,lawn=.42,earth=.34,surwarm=-.19,quiet=-.16,leaf=-.40),.65,.85)
alt(5,dict(dark=.60,white=-.34,sym=.58,pop=.42,coat=.31),.66,.86)
alt(6,dict(grass=-.29,leaf=-.22,earth=.66,surwarm=.58,coat=.51,quiet=-.64),.58,.81)
alt(6,dict(quiet=.56,pop=.25,focus=.53,leaf=1.13,coat=-.29,earth=.35),1.22,.79)
alt(7,dict(grass=-.10,lawn=.12,earth=.36,surwarm=.26,leaf=-.13,upper=.17,quiet=.01),.58,.85)
alt(7,dict(white=.73,coat=-.06,coatY=-.12,dark=-.43,pop=.48,legs=.38),1.15,.81)
alt(8,dict(sky=.03,sea=.13,surwarm=-.04,earth=-.28,hor=1.15,line=.88,illum=.54),.65,.85)
alt(9,dict(sky=-.08,earth=-.13,illum=-.26,upper=.59,quiet=.00,axis=1.03),.69,.80)
# Small offsets: make explicit multiple-comparison costs for having alternatives.
prior=[-.12,-.08,-.22,-.05,-.10,-.10,-.14,-.10,-.02,-.04]
for t,d in enumerate(D):
    s[block(2,'fc2')+'.weight'][d]=scoreScale*readmix[t]
    s[block(2,'fc2')+'.bias'][d]=scoreScale*(offsets[t]+prior[t])
    put('head',t,coord(d)/scoreScale)
# Scale references: keep the residual feature subspace close to common-mode-free.
# This is a weight constraint on output coefficients only. Equal corrections on
# the two scale rails leave the rail-to-rail difference unchanged.
for nm in ['patch']+[block(b,n) for b in range(3) for n in ['proj','fc2']]:
    ten=s[nm+'.weight'];corr=-.5*ten.double().sum(0);ten[14]+=corr.float();ten[15]+=corr.float()
    if nm!='patch':
        ten=s[nm+'.bias'];corr=-.5*ten.double().sum();ten[14]+=corr.float();ten[15]+=corr.float()
assert len(s)==42 and all(v.dtype==torch.float32 and bool(torch.isfinite(v).all()) for v in s.values())
torch.save(s,p/'programmed.pt')
