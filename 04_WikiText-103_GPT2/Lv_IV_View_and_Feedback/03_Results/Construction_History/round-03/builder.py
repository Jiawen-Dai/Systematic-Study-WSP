import numpy as np,json
from inference import zero_body,save_body
b=zero_body(); E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d'); J=json.load(open('/work/tokenizer.json'))['model']; V=J['vocab']; S=sorted(V,key=V.get); n=len(S);I=np.eye(768);m=E.mean(0);Y=E-m; C=Y.T@Y/n;pc=P.T@P/len(P); W=np.linalg.inv(C+.014*I)
def put(l,key,x):b['blocks.%d.'%l+key][:]=x
for i in range(3):put(i,'ln1.weight',1);put(i,'ln2.weight',1)
# prior: coarse contrasts and reciprocal vectors for specified token logit levels
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);u=-2.45*m
for mask,k in [(sp,1.3),(cap,.45)]:
 a=E[mask].mean(0)-E[~mask].mean(0);d=W@a;u+=k*d/(d@a)
spec='''10.8|Ġthe
10.4|Ġ, Ġ.
10.1|Ġof
9.8|Ġand Ġin
9.5|Ġto Ġa
9|Ġwas
8.5|Ġas Ġfor Ġby Ġthat Ġwith
8.2|Ġon Ġis ĠThe Ġat Ġfrom
7.9|Ġhis Ġit Ġan Ġwhich Ġwere Ġhad Ġhe Ġbe Ġare Ġ( Ġ) Ġ@
7.5|Ġnot Ġits Ġtheir Ġor Ġalso Ġone Ġhim Ġbut Ġhas Ġfirst Ġafter Ġthis Ġthey Ġwho ĠHe ĠIt Ġinto Ġout ĠIn Ġduring Ġwhen Ġwill Ġmore Ġ' Ġ\" Ġ ĊĊ
7.1|Ġher Ġbeen Ġhave Ġother Ġthan Ġtwo Ġsome Ġwould Ġall Ġabout Ġnew ĠA ĠThis Ġthese Ġthem Ġbetween Ġmost Ġonly Ġtime Ġyear Ġyears Ġover Ġshe Ġmade Ġ= Ċ @ -
6.4|Ġ: Ġ; Ġmay Ġcan Ġmany Ġunder Ġsuch Ġthen Ġboth Ġseveral Ġthrough Ġbefore Ġincluding Ġwhile Ġlater Ġearly Ġfollowing Ġbegan ĠUnited ĠAmerican Ġsecond Ġpart Ġwhere Ġthree Ġwell
5.1|ĠI Ġwe Ġyou Ġmy Ġme Ġyour Ġus Ġ? Ġ! s
3.4|. , 's ' : ; / ! ? ( ) \"'''
d={V[s]:float(val) for line in spec.splitlines() for val,ws in [line.split('|')] for s in ws.split() if s in V};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,np.array(list(d.values()))-a@u);b['ln_f.bias'][:]=u
# Syntax codebook, incl. explicit types used in tokenizer's byte alphabet
Cset={}
def L(k,s):Cset[k]=[V[t] for t in s.split() if t in V]
def word(k,s):L(k,' '.join('Ġ'+t for t in s.split()))
for line in '''DET the a an this these those his its their her each another every some our any
OF of
TO to
PRE in on at by from with for as over under without against during through since into near around before after among between until within
COP was were is are be been being
HAVE has had have
MOD would could did does will can should may must might do
NEG not never
AND and or but
SUB who which whether that when although while where because if since
PRN he she they we it I
QTY one two three four five six seven eight nine ten many more several
MON January February March April May June July August September October November December
N city place school man group life time year work day end government university country game band state film series station book album music army war village family land street world battle direction court period month house job member result problem design development season purpose town company province
J good small large big new old different important national modern original early late final first high low great main best public major similar complete long short strong young common traditional serious black white successful political special military local recent central general popular
V go appear come arrive run play say become leave allow take receive rise decide follow serve make get report start find enter look include create use form release win give keep hold represent work attend turn live lead join produce show continue fight return meet write establish lose carry obtain
VP came went became saw made began left received said gave kept took won wrote thought brought stood fell held
START The He It In She They However A This On During By After As At An His Following With When Although
OPEN (
CLOSE )
PER . ! ?
COM ,
QT \"
AP '
AT @
EQ ='''.splitlines():k,s=line.split(' ',1);word(k,s)
for k,s in [('DASH','-'),('AT2','@'),('CLIT','s'),('NL','Ċ'),('NL2','ĊĊ'),('SP','Ġ')]:L(k,s)
for k,end in [('PL',('s',)),('ED',('ed',)),('ING',('ing',)),('LY',('ly',)),('NN',('tion','sion','ment','ness','ity','ism','ship','ence','ance')),('JJ',('al','ous','ic','ive','able','less','ful','ish','ary'))]:Cset[k]=[i for i,s in enumerate(S) if s.startswith('Ġ') and len(s)>4 and s[1:].islower() and s.endswith(end)]
for k,f in [('CAP',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('FRAG',lambda s:s[:1].islower()),('NUM',lambda s:s.startswith('Ġ') and s[1:].isdigit()),('YEAR',lambda s:s.startswith('Ġ') and len(s)==5 and s[1:].isdigit()),('LOW',lambda s:s.startswith('Ġ') and s[1:2].islower())]: Cset[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for s in J['merges']:
 l,r=s.split();kids.setdefault(l,set()).add(r)
Cset['PFX']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not (kids[s]&{'s','ed','ly','ing'})]
for k,s in [('THE','the'),('AA','a an'),('BE','be'),('OCC','according due similar referred able trying decided attempted began used'),('PART','member members part parts series range set rest number majority population end beginning version consists lack source form example history sort kind battle city north south thousands instead because'),('KNOWN','known such served'),('BORN','located situated born appeared'),('DONE','developed designed written released produced directed followed'),('NEW','New'),('YORK','York Zealand Jersey'),('UNIT','United'),('USA','States Kingdom')]:word(k,s)
names=list(Cset);M=np.stack([Y[Cset[k]].mean(0) for k in names]);T=np.zeros((len(M),len(M)))
def rule(left,right,delta):T[np.ix_([names.index(i) for i in left.split()],[names.index(i) for i in right.split()])]+=delta
rs='''DET|DET OF TO PRE COP HAVE MOD AND SUB PRN PER COM CLOSE NL SP|-4
DET|J JJ N NN|1.4
DET|ING NUM CAP|.7
OF PRE|THE AA|2.2
OF PRE|CAP N NN ING QTY NUM MON|.8
OF PRE|OF PRE AUX HAVE MOD PER COM CLOSE AND|-3
TO|V BE|2.7
TO|THE AA|1.6
TO|OF TO COP HAVE MOD AND PER COM|-3
COP|ED|2.2
COP|J JJ AA NEG ING LY|1.5
COP|COP HAVE MOD PRN AND PER COM|-2.5
HAVE|ED|2.8
HAVE|COP NEG LY|1
MOD|V BE HAVE NEG|2.3
MOD|DET OF MOD COM PER|-3
PRN START|COP VP MOD HAVE ED|1.5
PRN|DET OF PRN PER COM|-3
SUB|COP HAVE PRN VP ED DET|1
COM|AND SUB|2
N NN PL|OF|1.6
N NN PL|PRE TO COP HAVE PER COM AND|.9
N NN PL|DET|-1.6
J JJ QTY|N NN PL|1.4
J JJ QTY|DET OF PRN COP HAVE AND PER COM|-2.3
LY|ED J JJ V|1.4
V VP ED ING|DET PRE TO|1.2
V VP ED ING|COP HAVE MOD VP|-1.6
PER NL|START|3.7
PER NL|CAP|1.7
PER|SP|3.3
PER NL|LOW OF TO COP HAVE MOD AND PER COM|-2.8
COM|PER COM|-4
OPEN|CAP NUM YEAR|1.2
CLOSE|COM PER|2
MON|NUM YEAR|3
NUM|PL COM CLOSE|1
CAP|CAP AP|.9
PFX|FRAG|3.5
PFX|LOW DET COM PER|-2
FRAG|FRAG|1.6
AT|DASH|10
DASH|AT2|9
AP|CLIT|9
SP|NL2|12
NL2|NL NL2|7
NL|EQ|3
EQ|EQ SP CAP|2.2
PART|OF|3.4
OCC|TO|4
KNOWN|PRE|1.7
BORN|PRE|2.1
DONE|PRE|1.8
UNIT|USA|6
NEW|YORK|4'''.replace(' AUX ',' COP ')
for line in rs.splitlines():l,r,val=line.split('|');rule(l,r,float(val))
# Reserved coordinates: clock 0-7, anchor 8/9, predecessor hash 12:76, syntax 80:80+n; rest payload
w=len(M);start=80+w;sd=np.sqrt(2*1024**2/768+8*95**2/768);gain=.052
# position-zero sentinel: decreasing softmax mass provides a shared monotone clock
Pc=P-P.mean(1,keepdims=True); mm=m-m.mean();pp=Pc+mm;U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0]
q=np.zeros((2304,768));bias=np.zeros(2304);bias[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0
# stagger centers in each clock coordinate; signed lanes with zero net write
out=np.zeros((768,768));sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):
 idx=slice(8*j,8*j+8);bias[1536+8*j:1536+8*j+8]=-ctr[j]-np.linspace(-.04,.04,8);out[j,idx]=sg[j]*850/8
put(0,'qkv.weight',q);put(0,'qkv.bias',bias);put(0,'attn_out.weight',out);ab=-m-P.mean(0);ab[8]=1024;ab[9]=-1024;put(0,'attn_out.bias',ab)
# dual class directions, with positional nuisance and overwritten coordinates omitted
def dual(ids,pos,eps):
 W=np.linalg.inv(C[np.ix_(ids,ids)]+pos*pc[np.ix_(ids,ids)]+.012*np.eye(len(ids)));g=M[:,ids]@W;g-=g.sum(1)[:,None]*(np.ones(len(ids))@W)[None,:]/W.sum();A=g@M[:,ids].T;d=np.linalg.solve(A+eps*np.diag(np.diag(A)),g);d/=np.sum(d*M[:,ids],axis=1)[:,None];D=np.zeros((w,768));D[:,ids]=d;return D
Di=dual(np.arange(10,768),1,.12);Do=dual(np.arange(start,768),0,.10)
# clipped class detectors; multiplex fixed forecast coefficients into protected lanes.
mi=np.zeros((768,768));mo=np.zeros_like(mi);mb=np.zeros(768);mi[:w]=mi[w:2*w]=6*sd*Di;mb[:w]=-1.5;mb[w:2*w]=-5.4;mo[80:start,:w]=T.T*3./3.9;mo[80:start,w:2*w]=-T.T*3./3.9;put(0,'mlp_in.weight',mi);put(0,'mlp_in.bias',mb);put(0,'mlp_out.weight',mo)
# whitening random hash of preserved token lanes (discard absolute-position variance)
ids=np.arange(start,768);cc=C[np.ix_(ids,ids)];a,vec=np.linalg.eigh(cc+pc[np.ix_(ids,ids)]+.002*np.eye(len(ids)));rot=np.linalg.qr(np.random.default_rng(81).normal(size=(len(ids),64)))[0];xs=((rot.T/np.sqrt(a))@vec.T);xs-=xs.mean(1,keepdims=True);xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs
# Previous token retrieval, signed difference term puts nearer positions first and content term suppresses self
q*=0;out*=0;bias*=0
for j in range(8):
 q[2*j,8]=-1;q[2*j,9]=1;q[768+2*j,j]=sg[j];q[2*j+1,j]=sg[j];q[768+2*j+1,8]=1;q[768+2*j+1,9]=-1
q[:16]*=12.;q[16:64]=sd*X[:48];q[768+16:768+64]=-1.9*sd*X[:48];q[1536:1600]=sd*X;out[12:76,:64]=np.eye(64)*3;put(1,'qkv.weight',q);put(1,'attn_out.weight',out)
# Induction cache: fetch following token(s) of similar predecessors. Split a single value code over heads.
q*=0;out*=0;H=len(ids);Aw=np.linalg.inv(cc+pc[np.ix_(ids,ids)]+.014*np.eye(H));Aw-=np.outer(Aw.sum(0),Aw.sum(0))/Aw.sum();Aw/=np.sum(Aw*cc)*gain/10
for h in range(12):
 sl=slice(64*h,64*h+64);q[sl]=sd*1.75*X;q[768+64*h:768+64*h+64,12:76]=sd/3*np.eye(64)
q[1536:1536+H,ids]=sd*Aw;out[ids,np.arange(H)]=1;put(2,'qkv.weight',q);put(2,'attn_out.weight',out)
# Linear paired GELUs lift stored grammar coefficients into logits
mi*=0;mo*=0;mi[:w,80:start]=sd/3*np.eye(w);mi[w:2*w,80:start]=-sd/3*np.eye(w);mo[:,:w]=Do.T*.80/gain;mo[:,w:2*w]=-Do.T*.80/gain;put(2,'mlp_in.weight',mi);put(2,'mlp_out.weight',mo)
b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')