import numpy as np,json
from inference import zero_body,save_body
b=zero_body();E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);n=len(S);I=np.eye(768);m=E.mean(0);Y=E-m;C=Y.T@Y/n;pc=P.T@P/1024;W=np.linalg.inv(C+.014*I)
def put(i,k,z):b[f'blocks.{i}.'+k][:]=z
for i in range(3):put(i,'ln1.weight',1);put(i,'ln2.weight',1)
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);u=-2.45*m
def add(a,k):
 global u;d=W@a;u+=k*d/(a@d)
for mask,k in [(sp,1.4),(cap,.55)]:add(E[mask].mean(0)-E[~mask].mean(0),k)
def words(t):return [V['Ġ'+s] for s in t.split() if 'Ġ'+s in V]
add(E[words('regiment district railway station county album historical died appointed was born national season film established league military church village city battle century located northern won served species published')].mean(0)-E[words('really gotta trying want guy guys blog stupid thing stuff myself guess yourself money totally feel awesome pretty believe okay look maybe talk folks anything everyone your you')] .mean(0),2.2)
levels='''10.8 Ġthe
10.4 Ġ, Ġ.
10.1 Ġof
9.8 Ġand Ġin
9.5 Ġto Ġa
9 Ġwas
8.5 Ġas Ġfor Ġby Ġthat Ġwith
8.2 Ġon Ġis ĠThe Ġat Ġfrom
7.9 Ġhis Ġit Ġan Ġwhich Ġwere Ġhad Ġhe Ġbe Ġare Ġ( Ġ) Ġ@
7.5 Ġnot Ġits Ġtheir Ġor Ġalso Ġone Ġhim Ġbut Ġhas Ġfirst Ġafter Ġthis Ġthey Ġwho ĠHe ĠIt Ġinto Ġout ĠIn Ġduring Ġwhen Ġmore Ġ' Ġ\" Ġ ĊĊ
7.1 Ġher Ġbeen Ġhave Ġother Ġthan Ġtwo Ġsome Ġwould Ġall Ġabout Ġnew ĠA ĠThis Ġthese Ġthem Ġbetween Ġmost Ġonly Ġtime Ġyear Ġyears Ġover Ġshe Ġmade Ġ= Ċ @ - s
6.4 Ġ: Ġ; Ġmay Ġcan Ġmany Ġunder Ġsuch Ġthen Ġboth Ġseveral Ġthrough Ġbefore Ġincluding Ġwhile Ġlater Ġearly Ġfollowing Ġbegan ĠUnited ĠAmerican Ġsecond Ġpart Ġwhere Ġthree Ġwell
4.9 ĠI Ġwe Ġyou Ġmy Ġme Ġyour Ġus Ġ? Ġ!
3.4 . , 's ' : ; / ! ? ( ) \"''';d={V[s]:float(z) for l in levels.splitlines() for z,*ss in [l.split()] for s in ss if s in V};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u
# English class dictionary
cs={k:words(s) for l in '''TH the
AR a an
DT this that these those his its their her each another every some our any
OF of
TO to
PP in on at by from with for as over under against during through since into near before after between
BE was were is are
BASE be been being
H has had have
MD would could did does will can should may must might do
NEG not never
AND and or but
SUB who which whether when although while where because if since
PR he she they we it I
Q one two three four five six seven many more several
MON January February March April May June July August September October November December
N city school man group life time year work day government country game band film station book music war family land world court month result problem season town
V go appear come run play say become leave allow take receive rise follow make get start find enter include form give keep hold represent join continue return meet write
J good small large new old important national early modern late high low first great main public major similar long strong local recent central popular military
VP came went became saw made began left gave kept took won wrote thought brought stood fell held
ST The He It In She They However A This On During By After As At An His Following With When Although
OP (
CL )
DOT . ! ?
COM ,
QT \"
AP '
AT @
EQ =
PART member members part parts series range rest number majority population end beginning version consists example history sort kind battle city north south instead because
OCC according due similar referred able trying decided attempted began
SUCH such known served
BORN located situated born appeared
DONE developed designed written released produced directed followed
NEW New
YORK York Jersey Zealand
UNIT United
USA States Kingdom'''.splitlines() for k,s in [l.split(' ',1)]};cs.update({k:[V[s]] for k,s in zip('DASH AT2 CLIT NL NL2 SP'.split(),['-','@','s','Ċ','ĊĊ','Ġ'])});low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()};
def inf(w,t):return {w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t if t[0] in 'aei' else '',w[:-1]+'i'+t if w.endswith('y') else ''}&low
verb={w for w in low if inf(w,'ed') and inf(w,'ing')};noun={w for w in low if (inf(w,'s') or inf(w,'es')) and not(inf(w,'ly') or inf(w,'ing') or inf(w,'ed'))};adj={w for w in low if inf(w,'ly') and w not in verb};
for k,ss in [('N',noun),('V',verb),('J',adj)]:cs[k]=list(set(cs[k])|{V['Ġ'+s] for s in ss})
for k,ts in [('PL',('s',)),('ED',('ed',)),('ING',('ing',)),('LY',('ly',))]:cs[k]=[V['Ġ'+w] for w in low if len(w)>3 and w.endswith(ts)]
for k,f in [('CAP',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('FR',lambda s:s[:1].islower()),('NUM',lambda s:s.startswith('Ġ') and s[1:].isdigit()),('LOW',lambda s:s.startswith('Ġ') and s[1:2].islower())]:cs[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for j in J['merges']:
 l,r=j.split();kids.setdefault(l,set()).add(r)
cs['PFX']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'s','ly','ed','ing'})];names=list(cs);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);w=len(M);T=np.zeros((w,w))
for l in '''TH AR DT:TH AR DT OF TO PP BE BASE H MD AND SUB PR DOT COM CL SP:-4;N PL J:1.4;CAP NUM ING:.65
PP OF:TH:2.5;AR DT:1.2;CAP ING NUM MON:.9;OF TO PP BE BASE H MD DOT COM AND:-3.6
TO:V BASE:2.8;TH AR:1.3;TO OF BE H MD COM DOT:-3
BE BASE:ED:2;J AR ING LY NEG:1.5;BE H MD PR AND DOT COM:-2.6
H:ED BASE:2.8;NEG LY:1
MD:V BASE H NEG:2.6;TH OF AR MD COM DOT:-3.4
PR:BE VP MD H ED:2.4;DT OF PR COM DOT TH:-3
SUB:BE H PR VP ED TH:1
COM:AND SUB:2.2;COM DOT:-4
N PL:OF:1.7;PP TO BE H DOT COM AND:1;TH AR DT:-1.8
J Q:N PL:1.6;TH DT AR OF PR BE H AND DOT COM:-2.5
V VP ED ING:TH AR DT PP TO:1.2;BE H MD VP:-1.7
LY:J ED V:1.6
DOT NL:ST:3.6;CAP:2;LOW OF TO BE H MD AND DOT COM:-3.1
DOT:SP:4.3
OP:CAP NUM:1.3
CL:COM DOT:1.8
MON:NUM:3.8
NUM:PL CL COM:1
CAP:CAP AP:.9
PFX:FR:4;LOW TH AR COM DOT:-2.3
FR:FR:1.4
AT:DASH:11
DASH:AT2:10
AP:CLIT:10
SP:NL2:13
NL2:NL NL2:8
NL:EQ:4
EQ:EQ SP CAP:2.5
PART:OF:3.7
OCC:TO:4.3
SUCH:PP:2
BORN DONE:PP:2.1
UNIT:USA:6
NEW:YORK:5'''.splitlines():
 left,s=l.split(':',1);aa=[names.index(t) for t in left.split()];
 for r in s.split(';'):
  dest,val=r.split(':');T[np.ix_(aa,[names.index(t) for t in dest.split()])]+=float(val)
st=80+w;ids=np.arange(st,768);sd=53.5;gain=.038
Pc=P-P.mean(1,keepdims=True);pp=Pc+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0]
q=np.zeros((2304,768));bias=np.zeros(2304);bias[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;out=np.zeros((768,768));sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bias[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
put(0,'qkv.weight',q);put(0,'qkv.bias',bias);put(0,'attn_out.weight',out);ab=-m-P.mean(0);ab[8:10]=[1024,-1024];put(0,'attn_out.bias',ab)
def dual(ids,pos):
 A=np.linalg.inv((C+pos*pc+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+.1*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros((w,768));o[:,ids]=D;return o
Di=dual(np.arange(10,768),1);Do=dual(ids,0);mi=np.zeros((768,768));mo=np.zeros_like(mi);mb=np.zeros(768);mi[:w]=mi[w:2*w]=6*sd*Di;mb[:w]=-1.65;mb[w:2*w]=-5.55;mo[80:st,:w]=T.T*3/3.9;mo[80:st,w:2*w]=-T.T*3/3.9;put(0,'mlp_in.weight',mi);put(0,'mlp_in.bias',mb);put(0,'mlp_out.weight',mo)
# position null space & token hashes
H=len(ids);ix=np.ix_(ids,ids);cc=C[ix];_,ep=np.linalg.eigh(pc[ix]+np.ones((H,H)));A=ep[:,:-60];a,e=np.linalg.eigh(A.T@cc@A);rng=np.random.default_rng(81);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs
q*=0;out*=0;bias*=0
for j in range(8):q[2*j,8:10]=[-12,12];q[768+2*j,j]=sg[j];q[2*j+1,j]=12*sg[j];q[768+2*j+1,8:10]=[1,-1]
q[16:64]=sd*X[:48];q[784:832]=-2.2*sd*X[:48];q[1536:1600]=sd*X;out[12:76,:64]=np.eye(64)*3;put(1,'qkv.weight',q);put(1,'attn_out.weight',out)
# topic mean and predecessor-conditioned copy, each encoding an eigenbasis of the allowed output space
q*=0;out*=0;pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=(Y[:,ids]-mu[ids])@A;cp=(Z.T*pr)@Z;del Z
for h in range(8):
 sl=slice(64*h,64*h+60);q[sl]=sd*1.8*X[:60];q[768+64*h:768+64*h+60,12:72]=sd/3*np.eye(60);q[64*h+60,8]=sd/1024; q[768+64*h+60,80+names.index('DASH')]=sd*.32
for h in range(8,12):
 for j in range(8):
  k=64*h+2*j;q[k,8:10]=[-.063,.063];q[768+k,j]=sg[j];q[k+1,j]=.063*sg[j];q[768+k+1,8:10]=[1,-1]
# tokens projected on eigenvectors, decode by reciprocal variances. split rank among caches
for off,count,D,cov,strength,reg,center in [(0,512,e,A.T@cc@A,12.,.012,False),(512,256,np.linalg.eigh(cp)[1],cp,.55,.006,True)]:
 D=D[:,-count:];F=A@D;var=np.diag(D.T@cov@D);scale=strength/(var+reg)
 if not center:scale/=np.sum(var/(var+reg))
 sl=slice(1536+off,1536+off+len(var));q[sl,ids]=sd*F.T
 if center:bias[sl]=-(mu[ids]@F)
 out[np.ix_(ids,np.arange(off,off+len(var)))]=F*(scale/gain)
put(2,'qkv.weight',q);put(2,'qkv.bias',bias);put(2,'attn_out.weight',out)
mi*=0;mo*=0;mi[:w,80:st]=sd/3*np.eye(w);mi[w:2*w,80:st]=-sd/3*np.eye(w);mo[:,:w]=Do.T*.92/gain;mo[:,w:2*w]=-Do.T*.92/gain;put(2,'mlp_in.weight',mi);put(2,'mlp_out.weight',mo);b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')