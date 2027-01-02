import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model'];mer=V['merges'];V=V['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(182)
def B(i,k):return b['blocks.%d.'%i+k]
for i in range(3):
 for t in ['ln1','ln2']:B(i,t+'.weight')[:]=1
def ids(t):return list(dict.fromkeys(V[s.replace('_','Ġ')] for s in t.split() if s.replace('_','Ġ') in V))
def ws(t):return ids(' '.join('_'+s for s in t.split()))
word=np.array([s.startswith('Ġ') for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);W=np.linalg.inv(C+.014*I);u=-2.45*m
for a,k in [(Y[word].mean(0)-Y[~word].mean(0),1.45),(Y[cap].mean(0)-Y[word&~cap].mean(0),.55),(Y[ws('state century government history war population army city court district species kingdom church battle period international')].mean(0)-Y[ws('you my yeah stuff guys cool awesome sorry wanna mom dad literally okay crazy stupid why hey')].mean(0),2.2)]:z=W@a;u+=k*z/(a@z)
d={};ls='_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _\' _" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , \'s \' : ; / ! ? ( )'
for t,k in zip(ls.split('|'),[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]):d.update(dict.fromkeys(ids(t),k))
a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,np.array(list(d.values()))-a@u);b['ln_f.bias'][:]=u;pr=np.exp(Y@u-np.max(Y@u));pr/=pr.sum();mu=pr@Y;cp=((Y-mu).T*pr)@(Y-mu)
cs={};decl='th:the|ar:a an|dt:this that these those each any another some all no both many most several every such other|of:of|to:to|pp:in at from on by with for into over after before during through under between against without around near within since|as:as like than until while although if when because|cj:and or but|be:was is were are am been being|bi:be|hv:has have had|md:will would may might must should can could did does do|rl:which who whom whose where|pr:he she they it we you I there|po:his its their her my your our whose|pe:him them us me himself themselves|av:also later first then still already previously often|nt:not never|st:The A An His Its Their This These It He She In During After Following However At As On By From Although|co:,|cl:. ! ?|op:(|cp:)|qt:"|ap:\'|eq:=|at:@|cn:: ;|and:and'
for row in decl.split('|'):
 k,t=row.split(':',1);cs[k]=ws(t)
cs.update(sp=ids('_'),nl=ids('ĊĊ'),lf=ids('Ċ'),da=ids('- /'),at2=ids('@'),ss=ids('s'),sy=ids('%'))
def filt(f):return [j for j,s in enumerate(S) if f(s)]
cs.update(n=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s[1:].isalpha() and s+'s' in V and s+'ing' not in V and s+'ed' not in V),pl=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s.endswith('s') and s[:-1] in V and len(s)>4),v=filt(lambda s:s.startswith('Ġ') and s+'ing' in V and s+'ed' in V),ed=filt(lambda s:s.startswith('Ġ') and s.endswith('ed') and s[1:].isalpha()),ing=filt(lambda s:s.startswith('Ġ') and s.endswith('ing') and s[1:].isalpha()),j=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and (s+'ly' in V or s.endswith(('ous','ful','ical','ive','less','able')))),ly=filt(lambda s:s.startswith('Ġ') and s.endswith('ly')),nm=filt(lambda s:s.startswith('Ġ') and len(s)>3 and s[1:].istitle() and s[1:].isalpha()),nu=filt(lambda s:s.startswith('Ġ') and s[1:].isdigit()),fr=filt(lambda s:not s.startswith('Ġ') and s.isalpha() and s.islower()),dg=filt(lambda s:s.isdigit()))
left=set(t.split(' ')[0] for t in mer if isinstance(t,str));cs['px']=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and len(s)>2 and len(s)<6 and s in left and s+'s' not in V and s+'ed' not in V and s+'ing' not in V)
cs={k:v for k,v in cs.items() if len(v)};keys=list(cs);M=np.array([Y[v].mean(0) for v in cs.values()]);w=len(M);T=np.zeros((w,w))
rules='''th ar dt po:th ar dt po of to pp cj be hv md rl pr pe co cl sp -4.5/n pl j 1.7/nm nu ing .8
of:th ar 2.4/nm n po ing 1.2/of to cj be bi md co cl -4
pp:th ar dt po 2.0/nm nu 1.5/pp of to be md co cl -3
to:v bi hv 2.8/th ar 1.2/ed ing of pp cj co cl be -2.5
as:th ar pr 1.1/co cl -2
cj and:th ar po dt nm pr 1/cj of co cl -3
be:ed ing j 2.1/ar nt av 1.5/be bi hv md of cl -3
bi:ed ing j 2.6/ar av .8/be bi hv md -3
hv:ed 2.6/nt av .9/be of hv -2
md:v bi hv 2.6/nt 1.8/pr md ed of cl -3.5
pr:be hv md 2.5/ed v av 1.4/pr pe of th ar -2
rl:be hv md pr 1.6/ed v 1/rl of co cl -3
pe:cl co pp 1.3/th ar pr -1.5
n pl nm:of co cl be pp 1.1/th ar dt po -1.6
nm:nm 1.5/fr .8
j:n pl 2.1/j .6/be cj of cl -1.4
ed:pp th ar po to 1.2/ed md -2
v:th ar pp po to .9/md be -1.5
ly:ed j v .9
nu:n pl at 1.8/dg .8/be pr -1.4
co:th pr cj and nm po rl 1.1/co cl -5
cl:st 4.8/nm 1.8/sp 3.5/th ar dt of to pp po cj be bi md co cl -4
st:n nm j 1/th ar of co cl -2
op:nm nu 2.2/cp cl -3
cp:cl co 2.8
qt:nm st 1
sp:nl 15/lf 11/n pl fr -2
nl:eq 6/st 4/lf nl 9/nm 1
lf:lf nl 8/eq 6/st 4
at:da 13
at2:fr 1.5/n j nm 1
da:at2 12
ap:ss 11
ss:n j pl 1.7
eq:eq 6/sp 5/nm 3
px:fr 2.8
fr:fr 1.3/cl co .6
dg:dg 1.6/at 1.5'''
for row in rules.splitlines():
 ks,ts=row.split(':');
 for g in ts.split('/'):
  v=g.split();
  for k in ks.split():
   for o in v[:-1]:
    if k in cs and o in cs:T[keys.index(k),keys.index(o)]+=float(v[-1])
broad='n pl v ed ing j ly nm nu fr dg px'.split();lex={}
for k in keys:
 if k not in broad:
  for j in cs[k]:
   lex[j]=k;s0=S[j];v='Ġ'+s0[1:].capitalize();
   if s0.startswith('Ġ') and len(s0)>1 and v in V:lex[V[v]]=k
Ma=np.vstack([Y[list(lex)],M[[keys.index(k) for k in broad]]]);Ta=T[[keys.index(k) for k in list(lex.values())+broad]]
def dual(ix,c,G,reg=.10):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=G[:,ix]@A;z=g@G[:,ix].T;g=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);g/=np.sum(g*G[:,ix],1)[:,None];o=np.zeros_like(G);o[:,ix]=g;return o
sd=53.5;gain=.035;ix0=np.arange(10,768);D=dual(ix0,C+p,Ma);O=dual(ix0,C,M);gs=112;s=gs+w;N=len(D);mi=B(0,'mlp_in.weight');mb=B(0,'mlp_in.bias');mo=B(0,'mlp_out.weight');mi[:N]=mi[N:2*N]=8*sd*D;mb[:N]=-3.15;mb[N:2*N]=-6.95;mo[gs:s,:N]=3/3.8*Ta.T;mo[gs:s,N:2*N]=-mo[gs:s,:N]
# Nonnegative pre-pooling topic features, then compressed rolling context at block 1.
topics='''album single records charts song music recording label released track band Billboard
guitar guitarist vocalist drums bass rock drummer singer tour punk
orchestra composer symphony opera piano concert conductor violin performed composed
film cinema director movie screenplay actress actor production studio cast scenes
episode television season series aired viewers broadcast network show episodes
game player Nintendo PlayStation games gameplay console level multiplayer graphics developers
author novel book novelist publication wrote publisher chapters story literary characters
painting artist exhibition museum portrait sculpture gallery art works painter
league goals club football team striker midfielder match Cup soccer scored
quarterback yards touchdown offense NFL football game bowl punt field
baseball innings batting pitcher Yankees runs roster Dodgers inning hits
cricket wicket wickets bowling batsman innings bowler Test overs runs
Olympic tournament medal event athlete championship final world gold silver won
race driver circuit lap cars Prix Grand car pole qualifying team
army battle regiment troops soldiers cavalry infantry attack forces campaign command
ship cruiser navy fleet vessel naval guns destroyer ships Navy crew
aircraft fighter flight engine aviation pilot squadron bomber flying air
county city municipal district town village settlement area population community located
valley mountain peak hills river lake south north miles elevation range
railway station route road highway junction traffic line train terminus opened
building architecture construction architect church cathedral tower facade floor roof built stone
king queen prince royal throne reign emperor son marriage dynasty crown duke
party elections election minister government political seats parliament votes elected office
court case defendant trial law Supreme ruled legal appeal charges judge
education school college university professor degree students scholar studied research
church bishop pope saint parish religion priest monastery abbey Christian religious
species genus birds habitat breeding male female eggs plumage feathers population
plants flowers tree species botanical genus leaves native fruit grows garden
patients medical treatment symptoms hospital disease clinical health therapy infection
power energy theory physical quantum mass particles electron field equations
orbit planet solar Earth launch mission star spacecraft stellar telescope space
software system processor computer data computing code program users version
company business corporation sales shares firm acquisition industry market financial
archaeological century ancient ruins temple excavations tomb site excavated evidence
hurricane storm tropical winds damage rainfall cyclone flooding landfall season
engine vehicle cars design production speed motor wheels chassis transmission
language languages word dialect linguistic alphabet words written speech grammar'''
G=np.array([Y[ws(t)].mean(0) for t in topics.splitlines()]);nt=len(G);G-=G.mean(0);A0=np.linalg.inv((C+.012*I)[10:,10:]);H=M[:,10:];za=H@A0;R0=A0-za.T@np.linalg.solve(za@H.T+np.diag(np.diag(za@H.T))*.13,za);g=G[:,10:]@R0;a=g@G[:,10:].T;g=np.linalg.solve(a+.55*np.diag(np.diag(a)),g);g/=np.sum(g*G[:,10:],1)[:,None];Z=np.zeros_like(G);Z[:,10:]=g
st=s+nt;en=st+nt;mi[2*N:2*N+nt]=sd*6*Z;mb[2*N:2*N+nt]=-1.3;mo[s:st,2*N:2*N+nt]=4*np.eye(nt)
# clock and anchor
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-52];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx
q=B(1,'qkv.weight');out=B(1,'attn_out.weight');
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64)
k=192;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for l,n,amp in [(4,.045,.72),(5,.35,.28)]:
 k=64*l;clk(q,k,n);q[1536+k:1536+k+nt,s:st]=sd*np.eye(nt);out[st:en,k:k+nt]=amp*np.eye(nt)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<4:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 else:clk(q,k,.056)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,11,.012,False),(512,256,c2,.48,.007,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,idx]=sd*F.T
 if top:qb[sl]=-mu[idx]@F
 out[np.ix_(idx,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=O.T*.98/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w]
# saturation of topic bump at 3.1; inactive if averaged evidence <.75
r=2*w;mi[r:r+nt,st:en]=mi[r+nt:r+2*nt,st:en]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.0;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain
b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')