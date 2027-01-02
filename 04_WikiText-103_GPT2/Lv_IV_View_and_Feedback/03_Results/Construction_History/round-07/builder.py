import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model']['vocab'];S=sorted(V,key=V.get);Y=E-E.mean(0);m=E.mean(0);C=Y.T@Y/len(Y);pc=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(823)
def B(i,k):return b['blocks.%d.'%i+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def wd(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return wd(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.55*m
def tilt(a,k):
 global u;z=W@a;u+=k*z/(z@a)
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);tilt(E[sp].mean(0)-E[~sp].mean(0),1.5);tilt(E[cap].mean(0)-E[~cap].mean(0),.5);tilt(E[ws('regiment district railway county historical appointed born season film established league military church village battle century located served species published')].mean(0)-E[ws('really trying want guy guys blog stupid thing stuff myself guess yourself totally feel awesome okay talk folks anything everyone')].mean(0),2.1)
levels=['_the','_, _.','_of','_and _in','_to _a','_was','_as _for _by _that _with','_on _is _The _at _from','_his _it _an _which _were _had _he _be _are _( _) _@',"_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ",'_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s','_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well','_I _we _you _my _me _your _us _? _!',". , 's ' : ; / ! ? ( )"]
d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in wd(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u;pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=Y-mu;cp=(Z.T*pr)@Z;del Z
# Lower-case tags are literal word classes, uppercase macros are source/target sets
sing='the a an of to in on at by from with for as was were is are be been has had have and or but it he they not his which that one The He It In'.split();cs={k:ws(k) for k in sing};ls='''dt this these those its their her each another every some our any
pp over under against during through into near before after between without among within
md would could did does will can should may must might do
rl who whether when although while where because if
pr she we I
qt two three four five six seven many more several
mo January February March April May June July August September October November December
st She They However A This On During By After As At An His Following With When Although
vp came went became saw made began left received said gave kept took won wrote thought brought stood fell held
op (
cl )
pe .
cm ,
qu \"
ap '
atmark @
eq =
part member members part parts range rest number majority population end beginning version consists example history kind battle city north south instead because
occ according due similar referred able trying decided attempted began
such such known served
born located situated born appeared
done developed designed written released produced directed followed''';cs.update({k:ws(s) for l in ls.splitlines() for k,s in [l.split(' ',1)]});cs.update({k:wd(s) for k,s in zip('ds at2 cli nl nl2 sp'.split(),['-','@','s','Ċ','ĊĊ','_'])});baseN=len(cs);low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()}
def inf(w,t):return bool({w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t,w[:-1]+'i'+t if w.endswith('y') else ''}&low)
for k,f in [('n',lambda s:inf(s,'s') and not(inf(s,'ing') or inf(s,'ed') or inf(s,'ly'))),('v',lambda s:inf(s,'ed') and inf(s,'ing')),('j',lambda s:inf(s,'ly') or s.endswith(('ous','ive','able','less'))),('pl',lambda s:len(s)>3 and s.endswith('s')),('ed',lambda s:len(s)>3 and s.endswith('ed')),('ing',lambda s:len(s)>4 and s.endswith('ing')),('av',lambda s:len(s)>4 and s.endswith('ly'))]:cs[k]=[V['Ġ'+s] for s in sorted(low) if f(s)]
cs.update(nm=np.where(cap)[0],fr=[i for i,s in enumerate(S) if s[:1].islower()],nu=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isdigit()],lo=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:2].islower()]);K=list(cs);w=len(K);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);T=np.zeros((w,w));macro={'D':'the a an dt his The','P':'in on at by from with for as pp In','BE':'was were is are be been','HJ':'has had have','CJ':'and or but','SJ':'rl which that','PR':'he it they pr He It','ST':'st He It In The','N':'n pl','V':'v ed vp ing'}
def group(ss):return [K.index(k) for t in ss.split() for k in macro.get(t,t).split()]
for l in '''D:D of to P BE HJ md CJ SJ PR pe cm cl sp -4/n pl j 1.6/nm nu ing .7
P of:the 2.6/a an dt his 1.3/nm ing nu mo 1/of to P BE HJ md pe cm CJ -3.4
to:v be have 2.8/the 1.5/to of was is md cm pe -3
BE:ed 2.2/j a an ing av not 1.5/BE HJ md PR CJ pe cm -2.5
HJ:ed been 3/not av 1
md:v be have not 2.8/D of md cm pe -3.2
PR:was were is are vp md HJ ed 2.6/D of PR cm pe -3
SJ:BE HJ PR vp ed the 1
cm:CJ SJ 2.3/cm pe -4
N:of 1.8/P to BE HJ pe cm CJ 1/D -1.7
j qt:n pl 1.7/D of PR BE HJ CJ pe cm -2.5
V:D P to 1.2/BE HJ md vp -1.6
av:j ed v 1.6
pe nl:ST 3.9/nm 1.8/lo of to was were is HJ md CJ pe cm -2.8
pe:sp 4.5
op:nm nu 1.4
cl:cm pe 2
mo:nu 4
nu:pl cl cm 1
nm:nm ap .9
fr:fr 1.7
atmark:ds 12
ds:at2 11
ap:cli 11
sp:nl2 14
nl2:nl nl2 9
nl:eq 4
eq:eq sp nm 3
part:of 4
occ:to 4.5
such:as 4
born:in 3.8
done:by 3.1'''.splitlines():
 src,ss=l.split(':');
 for r in ss.split('/'):
  dest,val=r.rsplit(' ',1);T[np.ix_(group(src),group(dest))]+=float(val)
# current/previous lexical class summaries, previous token hash, empirical posterior, untouched token features
p0=76;p1=p0+w;p2=p1+32;st=p2+w;ids=np.arange(st,768);ix=np.ix_(ids,ids);cc=C[ix];h=len(ids);sd=53.5;gain=.032
pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ids,c):
 A=np.linalg.inv((c+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+.095*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros_like(M);o[:,ids]=D;return o
Di=dual(np.arange(10,768),C+pc);Do=dual(ids,C+.10*cp);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:w]=mi[w:2*w]=9*sd*Di;mb[:w]=-2.85;mb[w:2*w]=-7.8;mo[p0:p1,:w]=3*np.eye(w)/4.95;mo[p0:p1,w:2*w]=-3*np.eye(w)/4.95
_,ep=np.linalg.eigh(pc[ix]+np.ones((h,h)));A=ep[:,:-42];ccp=A.T@cc@A;a,e=np.linalg.eigh(ccp);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs;rr=rng.choice([-1.,1.],size=(32,w));G=rr.copy()
for ii,(k,ls) in enumerate(macro.items()):
 for j in group(k):G[:,j]=.55*G[:,j]+.8*rr[:,ii]
q=B(1,'qkv.weight');o=B(1,'attn_out.weight');
def clk(k,sc):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-sc,sc];q[768+r,j]=sg[j];q[r+1,j]=sc*sg[j];q[768+r+1,8:10]=[1,-1]
for i in range(6):
 k=64*i;clk(k,14);ri=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*ri;q[768+k+16:768+k+64]=-2.6*sd*ri
 if i<4:q[1536+k:1600+k]=sd*X;o[12:76,k:k+64]=3*np.eye(64)/4
 else:q[1536+k:1568+k,p0:p1]=sd/3*G;o[p1:p2,k:k+32]=1.5*np.eye(32)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight');
for i in range(12):
 k=64*i
 if i<6 or i in [8,9]:q[k:k+64]=sd*1.65*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif i<8:clk(k,.07)
 else:q[k:k+32,p0:p1]=sd/3*1.55*G;q[768+k:800+k,p1:p2]=sd/3*np.eye(32)
# Split readouts: continuous lexical copy, topical mean, and the empirical class posterior.
cp2=A.T@cp[ix]@A
for off,cnt,cv,strength,reg,topic in [(0,384,.5*ccp+.5*cp2,12,.007,0),(384,128,cp2,.98,.007,1)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=strength/(v+reg)
 if not topic:amp/=np.sum(np.diag(Q.T@ccp@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,ids]=sd*F.T
 if topic:qb[sl]=-mu[ids]@F
 dec=F*(amp/gain)
 if not topic:
  yy=Y[list(d)[:65],:][:,ids];dec-=yy.T@np.linalg.solve(yy@yy.T+np.eye(len(yy))*1.3,yy@dec)
 o[np.ix_(ids,np.arange(off,off+len(v)))]=dec
for off,wt in [(512,.52),(640,.48)]:q[1536+off:1536+off+w,p0:p1]=sd/3*np.eye(w);o[p2:st,off:off+w]=18*wt*np.eye(w)
# Final slot posterior log transform implemented as a concave piecewise-linear GELU spline.
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mb=B(2,'mlp_in.bias');mi[:w,p0:p1]=sd/3*np.eye(w);mi[w:2*w,p0:p1]=-sd/3*np.eye(w);mo[:,:w]=Do.T@T.T*.76/gain;mo[:,w:2*w]=-mo[:,:w];f=2*w;ob=np.zeros(768)
for i,ii in enumerate(cs.values()):
 prob=np.clip(pr[ii].sum(),.006,.16);v=.70 if i<baseN else .32
 # prior mass, then observed excess mass against that background
 grid=np.array([0,.035,.13,.4,1.]);y=np.log1p(grid/(1.5*prob));sl=np.diff(y)/np.diff(grid);sl=np.diff(np.r_[0.,sl,0.]);ob-=v*Do[i]*np.log(1+1/1.5)/gain
 for a,coef in zip(grid,sl):
  mi[f,p2+i]=sd/18*55;mb[f]=-55*(a+.012);mo[:,f]=Do[i]*v*coef/(55*gain);f+=1
B(2,'mlp_out.bias')[:]=ob;b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')