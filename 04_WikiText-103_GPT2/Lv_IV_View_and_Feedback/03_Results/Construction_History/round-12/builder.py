import numpy as np,json,string
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(81)
def B(i,k):return b[f'blocks.{i}.'+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def ids(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return ids(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.43*m;sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);kids={};ff=np.ones(len(E));rk=np.maximum(np.arange(len(E))-250,6)
for j,g in enumerate(J['merges'],256):l,r=g.split();kids.setdefault(l,set()).add(r);ff[V[l]]-=rk[V[l]]/rk[j];ff[V[r]]-=rk[V[r]]/rk[j]
for a,k in [(E[sp].mean(0)-E[~sp].mean(0),.45),(E[cap].mean(0)-E[~cap].mean(0),.50),(E[ws('regiment district county appointed born film military church village battle century station released established species northern')].mean(0)-E[ws('really trying want guys blog stupid stuff myself guess totally feel awesome okay talk folks anything')].mean(0),2.3)]:z=W@a;u+=k*z/(a@z)
# Corpus-independent merge rank/fertility contrasts within matched spelling and frequency levels.
cat=np.array([('s' if s.startswith('Ġ') else 'b')+('l' if s.lstrip('Ġ').isascii() and s.lstrip('Ġ').isalpha() and s.lstrip('Ġ').islower() else 'c' if s.lstrip('Ġ').isascii() and s.lstrip('Ġ').istitle() else '-') for s in S]);rank=-np.log(rk)+.8*np.log(np.clip(.16+.84*ff,.035,1));g=Y@m;vec=m*0;den=0
for t in ['sl','bl','sc','bc']:
 for a in np.arange(-3.5,2.5,.3):
  jj=np.where((cat==t)&(g>=a)&(g<a+.3)&(np.arange(len(E))>=256))[0];n=len(jj)//4
  if n<10:continue
  jj=jj[np.argsort(rank[jj])];wt=min(n,100);vec+=wt*(E[jj[-n:]].mean(0)-E[jj[:n]].mean(0));den+=wt
u+=.34*W@(vec/den)
levels="_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , 's ' : ; / ! ? ( ) _- _[ _#".split('|');d={V['Ġ'+s]:6.15 if s.isupper() else 4.8 for s in string.ascii_letters if 'Ġ'+s in V};d.update({i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in ids(s)});a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u;pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=Y-mu;cp=(Z.T*pr)@Z;del Z
ls="th the|ar a an|dt this these those his its their her each another every any|of of|to to|in in|by by|as as|for for|pp on at from with over under during into after before between against|was was is|were were are|bi be|bn been being|hv had has have|md could would can will should may did does|ng not never|cj and or but|rl who which whether that when while where because if|pr he she it|they they we|mo January February March April May June July August September October November December|st The He She In They It A At On However This During After By His With When As Although|past made went became began saw gave left won held wrote took stood kept brought|co ,|pe .|op (|cl )|at @|ap '|eq =|part part member members number end version majority population series range one group kind because instead|occ according due similar referred able trying decided attempted used returned|born born located situated appeared|done designed written directed produced developed followed|such such known served|new New|yrk York Zealand Jersey|un United|us States Kingdom|world World|war War|prime Prime|minister Minister|well well";cs={k:ws(s) for line in ls.split('|') for k,s in [line.split(' ',1)]};cs.update({k:ids(s) for k,s in zip('ds at2 cli nl nl2 sp'.split(),['-','@','s','Ċ','ĊĊ','_'])});low=[s[1:] for s in S if s.startswith('Ġ') and s[1:].isalpha() and s[1:].islower()];ll=set(low)
for k,fn in [('n',lambda t:t+'s' in ll and t+'ing' not in ll and t+'ed' not in ll),('v',lambda t:(t+'ed' in ll or t+'d' in ll) and (t+'ing' in ll or t[:-1]+'ing' in ll)),('j',lambda t:t+'ly' in ll or t.endswith(('ous','ive','able'))),('pl',lambda t:len(t)>3 and t.endswith('s')),('ed',lambda t:t.endswith('ed')),('ing',lambda t:t.endswith('ing')),('av',lambda t:t.endswith('ly'))]:cs[k]=[V['Ġ'+t] for t in low if fn(t)]
cs.update(nm=np.where(cap)[0],fr=[i for i,s in enumerate(S) if s[:1].islower()],nu=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isdigit()],lo=[V['Ġ'+t] for t in low]);cs['px']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:2].islower() and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'ly','s','ed','ing'}) and ff[i]<.30];cs['cx']=[i for i,s in enumerate(S) if cap[i] and len(kids.get(s,()))>=max(3,len(s)-2) and ff[i]<.3];K=list(cs);w=len(K);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);T=np.zeros((w,w));macro={'D':'th ar dt','P':'in by as for pp','H':'was were bi bn hv md','B':'was were','S':'pr they','V':'v past ed ing'}
def gr(s):return [K.index(k) for t in s.split() for k in macro.get(t,t).split()]
for l in '''D:D of to P H cj rl S pe co cl sp -4.2/n pl j 1.6/nm nu ing .8
P of:th 2.6/ar dt 1.3/nm nu mo 1/of to P H pe co cj -3.7
as:ar 1.7/well 2.5
in:nu mo 1.2
by:nm .9
to:v bi 2.9/th ar 1.4/to of B hv md co pe -3
B bi bn:ed 2.4/j ar ing av ng 1.5/B bn hv md S cj pe co -2.7
hv:ed bn 3/ng av 1
md:v bi hv ng 2.9/D of md co pe -3
S:past md hv ed 2.3/D of S co pe -3
pr:was 3.1/were -2
they:were 3.1/was -2
rl:B hv S past ed th 1
co:cj rl 2.3/co pe -4
n pl:of 1.8/P to B hv pe co cj 1/D -1.8
j:n pl 1.8/D of S H cj pe co -2.5
V:D P to 1.3/B hv md past -1.6
av:j ed v 1.6
pe nl:st 4/nm 2/lo of to H cj pe co -3
pe:sp 4.5
op:nm nu 1.4
cl:co pe 2
mo:nu 4.2
nu:pl cl co 1
nm:nm ap 1
fr:fr 1.6
px cx:fr 4.5/lo th ar co pe -2.4
at:ds 12
ds:at2 11
ap:cli 11
sp:nl2 14
nl2:nl nl2 9
nl:eq 4
eq:eq sp nm 3
part:of 4
occ:to 4.5
born:in 3.5
done:by 3.3
such:as 4.5
well:as 3
new:yrk 5
un:us 6
world:war 4.2
prime:minister 6'''.splitlines():
 ss,rs=l.split(':');
 for r in rs.split('/'):
  tt,v=r.rsplit(' ',1);T[np.ix_(gr(ss),gr(tt))]+=float(v)
lex={};non=[]
for k,ii in cs.items():
 if k in 'st n v j pl ed ing av nm fr nu lo px cx'.split():non.append(k);continue
 for i in ii:
  lex[i]=k
  if S[i].startswith('Ġ') and S[i][1:].islower() and ('Ġ'+S[i][1:].capitalize()) in V:lex[V['Ġ'+S[i][1:].capitalize()]]=k
Ma=np.vstack([Y[list(lex)],M[[K.index(k) for k in non]]]);Ta=T[[K.index(k) for k in list(lex.values())+non]];n=len(Ma);s=116+w;idx=np.arange(s,768);ix=np.ix_(idx,idx);h=len(idx);sd=53.5;gain=.035;pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v;q[1536:1600]=.38*v;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ix,c,m):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();D=m[:,ix]@A;z=D@m[:,ix].T;D=np.linalg.solve(z+.10*np.diag(z.diagonal()),D);D/=np.sum(D*m[:,ix],1)[:,None];a=np.zeros_like(m);a[:,ix]=D;return a
D=dual(np.arange(10,768),C+p,Ma);O=dual(np.arange(10,768),C,M);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:n]=mi[n:2*n]=8*sd*D;mb[:n]=-3.15;mb[n:2*n]=-6.95;mo[116:s,:n]=Ta.T*3/3.8;mo[116:s,n:2*n]=-Ta.T*3/3.8;f=list(lex).index(V['Ġ.']);mo[112,[f,n+f]]=[3/3.8,-3/3.8]
_,ep=np.linalg.eigh(p[ix]+np.ones((h,h)));A=ep[:,:-54];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];X=np.zeros((64,768));xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X[:,idx]=xx
q=B(1,'qkv.weight');o=B(1,'attn_out.weight');
def clk(k,n):
 for j in range(8):r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
for i in range(4):
 k=i*64;clk(k,14);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.3*sd*R;q[1536+k:1600+k]=sd*X;o[12:76,k:k+64]=.75*np.eye(64)
clk(256,2.1);q[1792:1824]=sd*X[:32];o[80:112,256:288]=np.eye(32)*3
# Correct part of key norm bias, estimate ||previous code||^2 via paired GELU curvature.
mi=B(1,'mlp_in.weight');mo=B(1,'mlp_out.weight');d0=60;mi[:d0,12:12+d0]=sd/3*.25*np.eye(d0);mi[d0:2*d0,12:12+d0]=-sd/3*.25*np.eye(d0);mo[113,:2*d0]=1/(d0*.798*.25**2)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight');
for i in range(8):
 k=64*i
 if i<4:q[k:k+60]=sd*2.0*X[:60];q[768+k:768+k+60,12:72]=sd/3*np.eye(60)
 else:
  q[k:k+40]=sd*2.1*X[:40];q[768+k:768+k+40,12:52]=sd/3*np.eye(40);q[k+40:k+60,12:32]=sd/3*np.eye(20);q[768+k+40:768+k+60,80:100]=sd/3*6.4*np.eye(20);q[768+k+40:768+k+60]-=sd*6.4*.32*X[:20];q[768+k+40:768+k+60,12:32]-=sd/3*6.4*.22*np.eye(20)
 qb[k+60]=8;q[768+k+60,113]=-sd*3.2;q[768+k+60,112]=sd/3*3.4
for i in range(8,12):clk(64*i,.056)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,12,.012,False),(512,256,c2,.48,.007,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,idx]=sd*F.T
 if top:qb[sl]=-mu[idx]@F
 out=F*(amp/gain)
 if not top:
  y=Y[V['Ġ.'],idx];out-=np.outer(y,y@out)/(y@y)
 o[np.ix_(idx,np.arange(off,off+len(v)))]=out
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mi[:w,116:s]=sd/3*np.eye(w);mi[w:2*w,116:s]=-sd/3*np.eye(w);mo[:,:w]=O.T*.98/gain;mo[116:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')