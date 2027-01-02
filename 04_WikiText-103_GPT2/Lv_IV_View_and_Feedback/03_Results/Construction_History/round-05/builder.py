import numpy as np,json
from inference import zero_body,save_body
b=zero_body();E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);n=len(S);I=np.eye(768);m=E.mean(0);Y=E-m;C=Y.T@Y/n;pc=P.T@P/1024;W=np.linalg.inv(C+.014*I);rng=np.random.default_rng(81)
def put(i,k,z):b[f'blocks.{i}.'+k][:]=z
for i in range(3):put(i,'ln1.weight',1);put(i,'ln2.weight',1)
def words(t):return [V['Ġ'+s] for s in t.split() if 'Ġ'+s in V]
u=-2.45*m
def tilt(a,k):
 global u;d=W@a;u+=k*d/(a@d)
for mask,k in [(np.array([s.startswith('Ġ') and len(s)>1 for s in S]),1.4),(np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]),.55)]:tilt(E[mask].mean(0)-E[~mask].mean(0),k)
tilt(E[words('regiment district railway station county album historical died appointed born national season film established league military church village city battle century located northern won served species published')].mean(0)-E[words('really gotta trying want guy guys blog stupid thing stuff myself guess yourself money totally feel awesome pretty believe okay look maybe talk folks anything everyone')] .mean(0),2.2)
lev='''10.8 Ġthe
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
3.4 . , 's ' : ; / ! ? ( ) \"''';d={V[s]:float(z) for l in lev.splitlines() for z,*ss in [l.split()] for s in ss if s in V};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u
# Output slots with exact lexical members. Capitalized forms emit the corresponding lowercase rule.
lex={};src={};outs={};stage='The A An This These It He She They His Its In On During By After Before As At From When Although While With For Since However Following'.split()
lines='''TH the
AR a an
DT this that these those his its their her each another every some our any such
OF of
TO to
PP in on at by from with for as over under against during through since into near before after between out around until without among
BE was were is are
BI be
BN been being
HV has had have
MD would could did does will can should may must might do
NG not never
CJ and or but
RL who which whether when although while where because if
PR he she they we it I
OB him them themselves himself us me
QT one two three four five six seven both several many more
MO January February March April May June July August September October November December
OP (
CL )
PE . ! ?
CM , ; :
QU \"
AP '
AT @
EQ ='''
for l in lines.splitlines():
 k,ss=l.split(' ',1)
 for i in words(ss):lex[i]=k;src[i]=k
for t in stage:
 if 'Ġ'+t in V:i=V['Ġ'+t];lex[i]='ST';src[i]=lex.get(V.get('Ġ'+t.lower()),'AV')
for k,t in zip('DS AT2 S NL NL2 SP'.split(),['-','@','s','Ċ','ĊĊ','Ġ']):i=V[t];lex[i]=src[i]=k
# open-class morphological prototypes
low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()}
def inf(w,t):return {w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t if t[0] in 'aei' else '',w[:-1]+'i'+t if w.endswith('y') else ''}&low
ve={w for w in low if inf(w,'ed') and inf(w,'ing')};nn={w for w in low if (inf(w,'s') or inf(w,'es')) and not(inf(w,'ly') or inf(w,'ing') or inf(w,'ed'))};ad={w for w in low if inf(w,'ly') and w not in ve};Mset={};
for k,ws in [('N',nn),('V',ve),('J',ad),('PL',{w for s in nn for t in ['s','es'] for w in inf(s,t)}),('ED',{w for s in ve for w in inf(s,'ed')}|set('made said became held left took saw won began went brought wrote fell stood'.split())),('ING',{w for s in ve for w in inf(s,'ing')}),('AV',{w for s in ad for w in inf(s,'ly')})]:Mset[k]=[V['Ġ'+s] for s in ws if 'Ġ'+s in V]
for k,f in [('NM',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('FR',lambda s:s[:1].islower()),('NU',lambda s:s.startswith('Ġ') and s[1:].isdigit())]:Mset[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for z in J['merges']:l,r=z.split();kids.setdefault(l,set()).add(r)
Mset['PX']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'ly','s','ed','ing'})]; Mset['PT']=words('member members part parts series range rest number majority population end beginning version consists example history sort kind battle city north south instead because');Mset['OT']=words('according due similar referred able trying decided attempted began');Mset['LOC']=words('located situated born appeared');Mset['BY']=words('developed designed written released produced directed followed');Mset['SUC']=words('such known served');
# q(slot|class) relative mass, fixed by grammar. Unlisted slot takes a smoothed prior.
base='TH5 AR2 DT2 OF3 TO2 PP6 CJ3 RL1 PR2 OB.4 BE2 BI.25 BN.2 HV.6 MD1 NG.3 N11 PL4 J5 V3 ED4 ING2 AV2 NM12 ST2 NU3 FR8 CM4 PE4 OP1 CL1 SP1 QT1'.split();import re
def unpack(s):return {k:float(v) for t in s for k,v in [re.fullmatch(r'([A-Z]+)([.0-9]+)',t).groups()]}
base=unpack(base); raw='''TH N35 PL12 J20 NM20 ED2 ING3 NU4 AV1 FR1 OP.5
AR N46 J30 NM9 ED3 ING4 AV2 NU3 FR1
DT N38 PL20 J18 NM9 ED3 ING3 BE1 OF1 NU4
OF TH26 AR5 DT6 NM24 N15 PL7 ING6 NU7 OB1 J7
PP TH22 AR5 DT5 NM18 NU12 N12 PL7 J6 ING6 OB2
TO V42 BI8 HV2 TH14 AR4 DT3 NM9 N5 PL3 NU4 J2
CJ TH7 AR4 DT4 PP6 TO3 PR5 NM17 N6 PL4 J10 V6 ED9 AV4 NU4 ING6 BE2
RL PR11 TH10 AR5 DT5 NM8 BE17 MD9 HV3 PP4 ED17 AV2 N4 PL3 V4
PR BE23 HV8 MD12 ED32 V8 AV10 NG2 PP1
OB CM16 PE18 PP23 TO6 CJ9 RL4 ING5 ED2 CL3 FR1 OF2
BE ED27 AR13 TH8 J16 ING10 AV6 NG6 PP5 N3 PL2 NU3 NM3 TO2
BI ED31 J19 AR9 TH5 ING9 AV8 NG4 PP8 NU2 NM2
HV ED46 BN23 TH4 AR4 DT3 N5 PL3 NG4 AV6 TO2
MD V53 BI21 HV11 NG10 AV5
NG V23 BI10 J12 ED14 AV5 AR6 TH4 PP4 NM3 ING5 TO4
N OF14 PP13 TO5 CJ6 RL4 BE5 HV2 MD2 ED4 N5 PL2 NM2 FR3 CM12 PE12 CL2 OP2 ING2 V2
PL PP13 OF9 TO5 CJ6 RL4 BE7 HV3 MD3 ED5 N2 V3 CM12 PE12 CL3 OP2 ING2
J N40 PL18 NM10 J7 ING5 NU3 CJ4 PP3 OF1 TO2 FR2 AV1
V TH13 AR6 DT6 NM7 N8 PL6 TO10 PP13 OF2 RL4 NU3 CM4 PE5 ING3 OB2 AV4
ED TH11 AR6 DT6 NM6 PP19 TO12 N6 PL4 NU3 ING3 AV4 CM5 PE6 OB2 RL3
ING TH16 AR7 DT8 NM7 PP15 TO5 N10 PL6 NU3 AV4 CM6 PE6 OB2 RL1
AV ED20 J18 V12 ING9 TH5 AR4 PP8 AV3 CM8 PE4 PR1 N3
NM NM23 FR15 CM11 PE9 PP8 CJ4 BE4 ED4 RL3 OF4 TO3 NU2 N2 CL3 OP3
NU N15 PL18 CM14 PE6 PP8 CJ5 NM5 CL4 NU6 OF3 TO3 FR5 ED2 OP2
CM CJ14 RL10 PR7 TH8 AR4 DT3 PP11 NM10 ED6 ING7 N3 NU3 AV5 J2
PE ST42 NM33 SP22 OP2 NU2 FR1
OP NM37 NU20 N8 AV4 TH4 FR3 PP3 PE2 ST4 ING2
CL CM22 PE19 PP15 CJ8 TO5 BE5 N3 OF4 RL2 CL2
PX FR98 N1 NM1
FR FR29 NM10 PP8 N5 TH3 AR2 V3 OF3 ED2 J2 CM10 PE9 TO4 CJ5
MO NU67 CM8 PE5 PP8 OF6 TH2
QT PL36 N13 J8 OF15 NM9 ING2 ED2 PP4 PE3
NL ST38 NM37 NU5 N5 J5''';rows={l.split()[0]:unpack(l.split()[1:]) for l in raw.splitlines()};rows['BN']=rows['BE'];F=list(dict.fromkeys(list(lex.values())+list(Mset)));O=len(F); fs={k:i for i,k in enumerate(F)};T=np.zeros((O,O));gauge={'N':.16,'PL':.07,'V':.055,'ED':.065,'J':.085,'ING':.035,'AV':.02,'NM':.25,'FR':.23,'NU':.03};
for k,vals in rows.items():
 r={z:np.log(.055+.945*vals.get(z,0)/sum(vals.values())*sum(base.values())/p) for z,p in base.items()};offset=sum(r.get(z,0)*v for z,v in gauge.items());T[fs[k]]=[(r.get(z,0)-offset if z in base else min(0,-1-offset)) for z in F]
for k,z,s in [('AT','DS',12),('DS','AT2',11),('SP','NL2',15),('NL2','NL',10),('NL2','NL2',9),('NL','EQ',7),('EQ','EQ',5),('EQ','SP',6),('AP','S',11),('PT','OF',4),('OT','TO',4.8),('LOC','PP',2.7),('BY','PP',2.4),('SUC','PP',2.4)]:T[fs[k],fs[z]]+=s
ixs=list(src);ik=[src[i] for i in ixs]+list(Mset);ok=[lex[i] for i in ixs]+list(Mset);M=np.vstack([Y[ixs],*[Y[v].mean(0) for v in Mset.values()]]);D=len(M);Ain=T[[fs[k] for k in ik]];om=np.eye(O)[[fs[k] for k in ok]]
# physical layout: clocks, current and preceding bounded hashes, then slot forecast, then raw payload
st=144+O;ids=np.arange(st,768);ix=np.ix_(ids,ids);cc=C[ix];h=len(ids);sd=53.5;gain=.035
Pc=P-P.mean(1,keepdims=True);pp=Pc+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0];q=np.zeros((2304,768));qb=np.zeros(2304);qb[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;o=np.zeros((768,768));sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
put(0,'qkv.weight',q);put(0,'qkv.bias',qb);put(0,'attn_out.weight',o);ab=-m-P.mean(0);ab[8:10]=[1024,-1024];put(0,'attn_out.bias',ab)
def dual(ids,pos,reg):
 A=np.linalg.inv((C+pos*pc+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros_like(M);o[:,ids]=D;return o
Di=dual(np.arange(10,768),1,.11);Do=dual(ids,0,.10);mi=np.zeros((768,768));mo=np.zeros_like(mi);mb=np.zeros(768);mi[:D]=mi[D:2*D]=7*sd*Di;mb[:D]=-2.25;mb[D:2*D]=-6.1;mo[144:st,:D]=Ain.T*2./3.85;mo[144:st,D:2*D]=-Ain.T*2./3.85
# position-neutral, bounded token fingerprints
_,ep=np.linalg.eigh(pc[ix]+np.ones((h,h)));A=ep[:,:-50];ccp=A.T@cc@A;a,e=np.linalg.eigh(ccp);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs;f=2*D;mi[f:f+64]=mi[f+64:f+128]=sd*3*X;mb[f:f+64]=2.1;mb[f+64:f+128]=-2.1;mo[12:76,f:f+64]=2*np.eye(64);mo[12:76,f+64:f+128]=-2*np.eye(64);ob=np.zeros(768);ob[12:76]=-4.2;put(0,'mlp_in.weight',mi);put(0,'mlp_in.bias',mb);put(0,'mlp_out.weight',mo);put(0,'mlp_out.bias',ob)
q*=0;o*=0;qb*=0
def clock(k,scale):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-scale,scale];q[768+r,j]=sg[j];q[r+1,j]=scale*sg[j];q[768+r+1,8:10]=[1,-1]
for i in range(9):
 k=64*i;clock(k,16);rr=np.linalg.qr(rng.normal(size=(64,48)))[0].T;q[k+16:k+64,12:76]=sd/3.5*rr;q[768+k+16:768+k+64,12:76]=-2.8*sd/3.5*rr;q[1536+k:1600+k,12:76]=sd*np.eye(64);o[80:144,k:k+64]=np.eye(64)/9
put(1,'qkv.weight',q);put(1,'attn_out.weight',o);q*=0;o*=0
# Eight induction heads, four topic heads. Bound the query/key scores with the clipped hashes.
for i in range(8):
 k=64*i;q[k:k+64,12:76]=sd/3.5*2.6*np.eye(64);q[768+k:832+k,80:144]=sd/3.5*np.eye(64)
for i in range(8,12):clock(64*i,.068)
pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=(Y[:,ids]-mu[ids])@A;cp=(Z.T*pr)@Z;del Z
for off,count,Q,cv,s,reg,topic in [(0,512,e,ccp,14.,.012,False),(512,256,np.linalg.eigh(cp)[1],cp,.78,.008,True)]:
 Q=Q[:,-count:];F=A@Q;vv=np.diag(Q.T@cv@Q);amp=s/(vv+reg);amp=amp if topic else amp/np.sum(vv/(vv+reg));sl=slice(1536+off,1536+off+len(vv));q[sl,ids]=sd*F.T
 if topic:qb[sl]=-mu[ids]@F
 o[np.ix_(ids,np.arange(off,off+len(vv)))]=F*(amp/gain)
put(2,'qkv.weight',q);put(2,'qkv.bias',qb);put(2,'attn_out.weight',o);mi*=0;mo*=0;mi[:O,144:st]=sd/2*np.eye(O);mi[O:2*O,144:st]=-sd/2*np.eye(O);mo[:,:O]=Do.T@om*.88/gain;mo[:,O:2*O]=-mo[:,:O];put(2,'mlp_in.weight',mi);put(2,'mlp_out.weight',mo);b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')