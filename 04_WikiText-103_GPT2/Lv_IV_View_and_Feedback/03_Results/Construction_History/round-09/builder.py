import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model']['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(81)
def B(i,k):return b[f'blocks.{i}.'+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def ids(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return ids(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.45*m;sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);
for a,k in [(E[sp].mean(0)-E[~sp].mean(0),1.45),(E[cap].mean(0)-E[~cap].mean(0),.55),(E[ws('regiment district county appointed born film military church village battle century station released established species northern')].mean(0)-E[ws('really trying want guys blog stupid stuff myself guess totally feel awesome okay talk folks anything')].mean(0),2.2)]:d=W@a;u+=k*d/(a@d)
levels="_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , 's ' : ; / ! ? ( )".split('|');d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in ids(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u;pr=Y@u;pr=np.exp(.83*(pr-pr.max()));pr/=pr.sum();mu=pr@Y;Z=Y-mu;cp=(Z.T*pr)@Z;del Z
ls="th the|ar a an|dt this these those his its their her each every another|of of|to to|pp in on at from by for with as over under during into after before between against|be was were is are|bi be been being|hv had has have|md could would can will should may did does|ng not never|cj and or but|rl who which whether that when while where because if|pr he she it they we|mo January February March April May June July August September October November December|st The He She In They It A At On However This During After By His With When As Although|n city man place year time group game film war school team work result river town series life government album|v give take return develop come go leave play join run make look serve use become get find receive produce work help|j good large old new major first early original general public local small high military long special different best young|past made went became began saw gave left won held wrote took stood kept brought|co ,|pe .|op (|cl )|at @|ap '|eq =|part part member number end version majority population series range one group kind because instead|occ according due similar referred able tried trying decided|born born located situated appeared|done designed written directed produced developed";cs={k:ws(s) for line in ls.split('|') for k,s in [line.split(' ',1)]};cs.update({k:ids(s) for k,s in zip('ds at2 cli nl nl2 sp'.split(),['-','@','s','Ċ','ĊĊ','_'])});low=[s[1:] for s in S if s.startswith('Ġ') and s[1:].isalpha() and s[1:].islower()];ls=set(low)
for k,fn in [('n',lambda t:t+'s' in ls and t+'ing' not in ls and t+'ed' not in ls),('v',lambda t:(t+'ed' in ls or t+'d' in ls) and (t+'ing' in ls or t[:-1]+'ing' in ls)),('j',lambda t:t+'ly' in ls or t.endswith(('ous','ive','able'))),('pl',lambda t:len(t)>3 and t.endswith('s')),('ed',lambda t:t.endswith('ed')),('ing',lambda t:t.endswith('ing')),('av',lambda t:t.endswith('ly'))]:cs[k]=list(set(cs.get(k,[]))|{V['Ġ'+t] for t in low if fn(t)})
cs.update(nm=np.where(cap)[0],fr=[i for i,s in enumerate(S) if s[:1].islower()],nu=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isdigit()],lo=[V['Ġ'+t] for t in low]);K=list(cs);w=len(K);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);T=np.zeros((w,w));
for l in '''th ar dt:th ar dt of to pp be bi hv md cj rl pr pe co cl sp -4/n pl j 1.7/nm nu ing .7
pp of:th 2.7/ar dt 1.4/nm nu mo 1/of to pp be bi hv md pe co cj -3.8
to:v bi 2.9/th ar 1.5/to of be hv md co pe -3
be bi:ed 2.4/j ar ing av ng 1.5/be hv md pr cj pe co -2.6
hv:ed bi 3/ng av 1
md:v bi hv ng 2.9/th ar of md co pe -3
pr:be past md hv ed 2.7/th ar dt of pr co pe -3
rl:be hv pr past ed th 1
co:cj rl 2.3/co pe -4
n pl:of 1.8/pp to be hv pe co cj 1/th ar dt -1.8
j:n pl 1.8/th dt ar of pr be hv cj pe co -2.5
v past ed ing:th ar dt pp to 1.3/be hv md past -1.6
av:j ed v 1.6
pe nl:st 4/nm 2/lo of to be hv md cj pe co -3
pe:sp 4.5
op:nm nu 1.4
cl:co pe 2
mo:nu 4
nu:pl cl co 1
nm:nm ap 1
fr:fr 1.7
at:ds 12
ds:at2 11
ap:cli 11
sp:nl2 14
nl2:nl nl2 9
nl:eq 4
eq:eq sp nm 3
part:of 3.8
occ:to 4.5
born done:pp 2.3'''.splitlines():
 ss,rs=l.split(':');
 for r in rs.split('/'):
  tt,v=r.rsplit(' ',1);T[np.ix_([K.index(t) for t in ss.split()],[K.index(t) for t in tt.split()])]+=float(v)
s=84+w;idx=np.arange(s,768);ix=np.ix_(idx,idx);h=len(idx);sd=53.5;gain=.038;pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v;q[1536:1600]=.38*v;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ix,c):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();D=M[:,ix]@A;z=D@M[:,ix].T;D=np.linalg.solve(z+.10*np.diag(z.diagonal()),D);D/=np.sum(D*M[:,ix],1)[:,None];a=np.zeros_like(M);a[:,ix]=D;return a
D=dual(np.arange(10,768),C+p);O=dual(idx,C);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:w]=mi[w:2*w]=6*sd*D;mb[:w]=-1.65;mb[w:2*w]=-5.55;mo[84:s,:w]=T.T*3/3.9;mo[84:s,w:2*w]=-T.T*3/3.9
_,ep=np.linalg.eigh(p[ix]+np.ones((h,h)));A=ep[:,:-54];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];X=np.zeros((64,768));xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X[:,idx]=xx
# mark first position, compute a quadratic token identity norm using symmetric GELUs
f=2*w;a=pp[0,idx];vm=np.linalg.solve(C[ix]+pp[1:,idx].T@pp[1:,idx]/1023+.0001*np.eye(h),a);vm/=vm@a;mi[f:f+2,idx]=sd*vm*12;mb[f:f+2]=[-3,-9];mo[80,f:f+2]=[2,-2];f+=2;mi[f:f+48]=sd*.24*X[:48];mi[f+48:f+96]=-sd*.24*X[:48];mo[81,f:f+96]=(.27/(.798*.24**2));
q=B(1,'qkv.weight');qb=B(1,'qkv.bias');o=B(1,'attn_out.weight');
def clk(k,n):
 for j in range(8):r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
for i in range(3):
 k=i*64;clk(k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.3*sd*R;q[1536+k:1600+k]=sd*X;o[12:76,k:k+64]=np.eye(64)
k=192;q[k:k+48]=sd*2.16*X[:48];q[768+k:768+k+48]=sd*X[:48];q[k+48,81]=sd*8;q[768+k+48,80]=sd/12;q[1536+k,80]=sd/12;o[82,k]=20
# Nonlinear log novelty, repack for use in softmax key.
mi=B(1,'mlp_in.weight');mo=B(1,'mlp_out.weight');mb=B(1,'mlp_in.bias');grid=np.array([0,.04,.15,.45,1.]);sl=np.diff(np.log(grid+.030))/np.diff(grid);sl=np.diff(np.r_[0.,sl,0.]);
for j,(a,v) in enumerate(zip(grid,sl)):mi[j,82]=sd/20*40;mb[j]=-40*a;mo[83,j]=v/5
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight');
for i in range(7):k=i*64;q[k:k+64]=sd*1.7*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
for i in range(7,12):k=64*i;clk(k,.056);qb[k+16]=8;q[768+k+16,83]=sd/8
for off,cnt,cv,g,reg,top in [(0,448,.8*cc+.2*c2,12,.012,False),(448,320,c2,1.4,.006,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,idx]=sd*F.T
 if top:qb[sl]=-mu[idx]@F
 o[np.ix_(idx,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mi[:w,84:s]=sd/3*np.eye(w);mi[w:2*w,84:s]=-sd/3*np.eye(w);mo[:,:w]=O.T*1.08/gain;mo[:,w:2*w]=-mo[:,:w];f=2*w;mi[f:f+8,:8]=np.eye(8);mi[f+8:f+16,:8]=-np.eye(8);mo[:8,f:f+8]=-sd*np.eye(8);mo[:8,f+8:f+16]=sd*np.eye(8);rad=5.6;B(2,'mlp_out.bias')[8:10]=[-1024+rad/gain/np.sqrt(2),1024-rad/gain/np.sqrt(2)];b['ln_f.weight'][idx]=rad/np.sqrt(768);save_body(b,'body.f32')