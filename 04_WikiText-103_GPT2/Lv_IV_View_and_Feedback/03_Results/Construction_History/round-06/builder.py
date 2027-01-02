import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);n=len(S);m=E.mean(0);Y=E-m;C=Y.T@Y/n;pc=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(280)
def B(i,k):return b['blocks.%d.'%i+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def wd(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return wd(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.45*m
def add(a,v):
 global u;d=W@a;u+=v*d/(a@d)
for mask,k in [(np.array([s.startswith('Ġ') and len(s)>1 for s in S]),1.4),(np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]),.55)]:add(E[mask].mean(0)-E[~mask].mean(0),k)
add(E[ws('regiment district railway county album historical appointed born season film established league military church village battle century located northern served species published')].mean(0)-E[ws('really gotta trying want guy guys blog stupid thing stuff myself guess yourself money totally feel awesome okay talk folks anything everyone')].mean(0),2.0)
levels=['_the','_, _.','_of','_and _in','_to _a','_was','_as _for _by _that _with','_on _is _The _at _from','_his _it _an _which _were _had _he _be _are _( _) _@','_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _\' _" _ ĊĊ','_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s','_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well','_I _we _you _my _me _your _us _? _!',". , 's ' : ; / ! ? ( ) "]
d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in wd(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u
pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=Y-mu;Cp=(Z.T*pr)@Z;del Z
ls='''th the The
ar a an A An
dt this these those his its their her each another every some our any
of of
to to
pp in on at by from with for as over under against during through since into near before after between
be was were is are
bi be been being
hv has had have
md would could did does will can should may must might do
ng not never
cj and or but
rl who which whether that when although while where because if
pr he she they we it He She It They
qt one two three four five six seven many more several
mo January February March April May June July August September October November December
n city place school man group life time year work day government country game band film series station book music army war family land world court month member result problem season town company
v go appear come arrive run play say become leave allow take receive rise decide follow make get report start find enter include create use form win give keep hold represent work join produce fight return meet write establish lose
j good small large big new old different important national modern original early late final first high low great main best public major similar long short strong young common successful political military local recent central popular
vp came went became saw made began left received said gave kept took won wrote thought brought stood fell held
st The He It In She They However A This On During By After As At An His Following With When Although
op (
cl )
pe . ! ?
cm ,
ap '
at @
eq =
part member members part parts series range rest number majority population end beginning version consists lack source form example history sort kind battle city north south instead because
occ according due similar referred able trying decided attempted began
such such known served
born located situated born appeared
done developed designed written released produced directed followed''';cs={k:ws(s) for l in ls.splitlines() for k,s in [l.split(' ',1)]};cs.update({k:wd(s) for k,s in zip('ds at2 cli nl nl2 sp'.split(),['-','@','s','Ċ','ĊĊ','_'])});low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()}
def inf(w,t):return bool({w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t,w[:-1]+'i'+t if w.endswith('y') else ''}&low)
for k,f in [('n',lambda s:inf(s,'s') and not(inf(s,'ing') or inf(s,'ed') or inf(s,'ly'))),('v',lambda s:inf(s,'ed') and inf(s,'ing')),('j',lambda s:inf(s,'ly') or s.endswith(('ous','ive','able','less'))),('pl',lambda s:len(s)>3 and s.endswith('s')),('ed',lambda s:len(s)>3 and s.endswith('ed')),('ing',lambda s:len(s)>4 and s.endswith('ing')),('av',lambda s:len(s)>4 and s.endswith('ly'))]:cs[k]=list(set(cs.get(k,[]))|{V['Ġ'+s] for s in low if f(s)})
for k,f in [('nm',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('fr',lambda s:s[:1].islower()),('nu',lambda s:s.startswith('Ġ') and s[1:].isdigit()),('lo',lambda s:s.startswith('Ġ') and s[1:2].islower())]:cs[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for s in J['merges']:l,r=s.split();kids.setdefault(l,set()).add(r)
cs['px']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'ly','s','ed','ing'})];K=list(cs);w=len(K);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);T=np.zeros((w,w))
for l in '''th ar dt:th ar dt of to pp be bi hv md cj rl pr pe cm cl sp -4/n pl j 1.6/nm nu ing .7
pp of:th 2.6/ar dt 1.4/nm ing nu mo 1/of to pp be bi hv md pe cm cj -3.8
to:v bi 2.8/th ar 1.4/to of be hv md cm pe -3
be bi:ed 2.2/j ar ing av ng 1.5/be hv md pr cj pe cm -2.7
hv:ed bi 3/ng av 1
md:v bi hv ng 2.7/th of ar md cm pe -3.4
pr:be vp md hv ed 2.6/dt of pr cm pe th -3
rl:be hv pr vp ed th 1
cm:cj rl 2.2/cm pe -4
n pl:of 1.8/pp to be hv pe cm cj 1/th ar dt -1.8
j qt:n pl 1.7/th dt ar of pr be hv cj pe cm -2.6
v vp ed ing:th ar dt pp to 1.25/be hv md vp -1.8
av:j ed v 1.6
pe nl:st 3.9/nm 2/lo of to be hv md cj pe cm -3.2
pe:sp 4.5
op:nm nu 1.4
cl:cm pe 2
mo:nu 3.8
nu:pl cl cm 1
nm:nm ap .9
px:fr 4/lo th ar cm pe -2.5
fr:fr 1.5
at:ds 12
ds:at2 10
ap:cli 11
sp:nl2 14
nl2:nl nl2 8
nl:eq 4
eq:eq sp nm 2.5
part:of 3.8
occ:to 4.4
such born done:pp 2.3'''.splitlines():
 src,ss=l.split(':');
 for r in ss.split('/'):
  *ot,val=r.split();T[np.ix_([K.index(x) for x in src.split()],[K.index(x) for x in ot])]+=float(val)
# clock and analysis spaces
st=144+w;ids=np.arange(st,768);ix=np.ix_(ids,ids);cc=C[ix];h=len(ids);sd=53.5;gain=.035
Pc=P-P.mean(1,keepdims=True);pp=Pc+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ids,c):
 A=np.linalg.inv((c+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+.12*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros_like(M);o[:,ids]=D;return o
Di=dual(np.arange(10,768),C+pc);Do=dual(ids,.75*C+.25*Cp);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:w]=mi[w:2*w]=6*sd*Di;mb[:w]=-1.6;mb[w:2*w]=-5.5;mo[144:st,:w]=T.T*2/3.9;mo[144:st,w:2*w]=-T.T*2/3.9
_,ep=np.linalg.eigh(pc[ix]+np.ones((h,h)));A=ep[:,:-50];ccp=A.T@cc@A;a,e=np.linalg.eigh(ccp);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs;f=2*w;mi[f:f+64]=mi[f+64:f+128]=sd*3*X;mb[f:f+64]=2.1;mb[f+64:f+128]=-2.1;mo[12:76,f:f+64]=2*np.eye(64);mo[12:76,f+64:f+128]=-2*np.eye(64);B(0,'mlp_out.bias')[12:76]=-4.2
q=B(1,'qkv.weight');o=B(1,'attn_out.weight');
def clk(k,sc):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-sc,sc];q[768+r,j]=sg[j];q[r+1,j]=sc*sg[j];q[768+r+1,8:10]=[1,-1]
for i in range(8):
 k=64*i;clk(k,16);rr=np.linalg.qr(rng.normal(size=(64,48)))[0].T;q[k+16:k+64,12:76]=sd/3.5*rr;q[768+k+16:768+k+64,12:76]=-2.8*sd/3.5*rr;q[1536+k:1600+k,12:76]=sd*np.eye(64);o[80:144,k:k+64]=np.eye(64)/8
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight')
for i in range(8):
 k=64*i;q[k:k+64,12:76]=sd/3.5*2*np.eye(64);q[768+k:832+k,80:144]=sd/3.5*np.eye(64)
for i in range(8,12):clk(64*i,.08 if i<10 else .01)
# Sharpen the measured rarity response through a prior-moment metric and shrink common directions.
cp=A.T@Cp[ix]@A
for off,cnt,cv,strength,reg,topic in [(0,512,.62*ccp+.38*cp,10,.012,0),(512,256,cp,.84,.007,1)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=strength/(v+reg)
 if not topic:amp/=np.sum(np.diag(Q.T@ccp@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,ids]=sd*F.T
 if topic:qb[sl]=-mu[ids]@F
 o[np.ix_(ids,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mi[:w,144:st]=sd/2*np.eye(w);mi[w:2*w,144:st]=-sd/2*np.eye(w);mo[:,:w]=Do.T*1.05/gain;mo[:,w:2*w]=-mo[:,:w];b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')