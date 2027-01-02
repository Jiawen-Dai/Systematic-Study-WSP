import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(182);sd=53.5;gain=.035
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
cs={};decl='th:the|ar:a an|dt:this that these those each any another some all no both many most several every such other|of:of|to:to|pp:in at from on by with for into over after before during through under between against without around near within since|as:as like than until while although if when because|cj:and or but|be:was is were are am been being|bi:be|hv:has have had|md:will would may might must should can could did does do|rl:which who whom whose where|pr:he she they it we you I there|po:his its their her my your our|pe:him them us me himself themselves|av:also later first then still already previously often|nt:not never|st:The A An His Its Their This These It He She In During After Following However At As On By From Although|co:,|cl:. ! ?|op:(|cp:)|qt:"|ap:\'|eq:=|at:@|cn:: ;'
for row in decl.split('|'):
 k,t=row.split(':',1);cs[k]=ws(t)
cs.update(sp=ids('_'),nl=ids('ĊĊ'),lf=ids('Ċ'),da=ids('- /'),at2=ids('@'),ss=ids('s'),sy=ids('%'))
def filt(f):return [j for j,s in enumerate(S) if f(s)]
cs.update(n=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s[1:].isalpha() and s+'s' in V and s+'ing' not in V and s+'ed' not in V),pl=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s.endswith('s') and s[:-1] in V and len(s)>4),v=filt(lambda s:s.startswith('Ġ') and s+'ing' in V and s+'ed' in V),ed=filt(lambda s:s.startswith('Ġ') and s.endswith('ed') and s[1:].isalpha()),ing=filt(lambda s:s.startswith('Ġ') and s.endswith('ing') and s[1:].isalpha()),j=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and (s+'ly' in V or s.endswith(('ous','ful','ical','ive','less','able')))),ly=filt(lambda s:s.startswith('Ġ') and s.endswith('ly')),nm=filt(lambda s:s.startswith('Ġ') and len(s)>3 and s[1:].istitle() and s[1:].isalpha()),nu=filt(lambda s:s.startswith('Ġ') and s[1:].isdigit()),fr=filt(lambda s:not s.startswith('Ġ') and s.isalpha() and s.islower()),dg=filt(lambda s:s.isdigit()))
left={t.split(' ')[0] for t in J['merges']};cs['px']=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and 2<len(s)<6 and s in left and s+'s' not in V and s+'ed' not in V and s+'ing' not in V);cs={k:v for k,v in cs.items() if len(v)};keys=list(cs);M=np.array([Y[v].mean(0) for v in cs.values()]);w=len(M);T=np.zeros((w,w));rules='''th ar dt po:th ar dt po of to pp cj be hv md rl pr pe co cl sp -4.5/n pl j 1.7/nm nu ing .8|of:th ar 2.4/nm n po ing 1.2/of to cj be bi md co cl -4|pp:th ar dt po 2.0/nm nu 1.5/pp of to be md co cl -3|to:v bi hv 2.8/th ar 1.2/ed ing of pp cj co cl be -2.5|as:th ar pr 1.1/co cl -2|cj:th ar po dt nm pr 1/cj of co cl -3|be:ed ing j 2.1/ar nt av 1.5/be bi hv md of cl -3|bi:ed ing j 2.6/ar av .8/be bi hv md -3|hv:ed 2.6/nt av .9/be of hv -2|md:v bi hv 2.6/nt 1.8/pr md ed of cl -3.5|pr:be hv md 2.5/ed v av 1.4/pr pe of th ar -2|rl:be hv md pr 1.6/ed v 1/rl of co cl -3|pe:cl co pp 1.3/th ar pr -1.5|n pl nm:of co cl be pp 1.1/th ar dt po -1.6|nm:nm 1.5/fr .8|j:n pl 2.1/j .6/be cj of cl -1.4|ed:pp th ar po to 1.2/ed md -2|v:th ar pp po to .9/md be -1.5|ly:ed j v .9|nu:n pl at 1.8/dg .8/be pr -1.4|co:th pr cj nm po rl 1.1/co cl -5|cl:st 4.8/nm 1.8/sp 3.5/th ar dt of to pp po cj be bi md co cl -4|op:nm nu 2.2/cp cl -3|cp:cl co 2.8|qt:nm st 1|sp:nl 15/lf 11/n pl fr -2|nl:eq 6/st 4/lf nl 9/nm 1|lf:lf nl 8/eq 6/st 4|at:da 13|at2:fr 1.5/n j nm 1|da:at2 12|ap:ss 11|ss:n j pl 1.7|eq:eq 6/sp 5/nm 3|px:fr 2.8|fr:fr 1.3/cl co .6|dg:dg 1.6/at 1.5'''
def vec(ts):
 t=np.zeros(w)
 for g in ts.split('/'):
  v=g.split()
  for o in v[:-1]:t[keys.index(o)]+=float(v[-1])
 return t
for row in rules.split('|'):
 ks,ts=row.split(':')
 for k in ks.split():T[keys.index(k)]+=vec(ts)
broad='n pl v ed ing j ly nm nu fr dg px'.split();lex={}
for k in keys:
 if k not in broad+['st']:
  for j in cs[k]:
   lex[j]=k;s0=S[j];v='Ġ'+s0[1:].capitalize()
   if s0.startswith('Ġ') and len(s0)>1 and v in V:lex[V[v]]=k
kl=list(lex.values())+broad;Ma=np.vstack([Y[list(lex)],M[[keys.index(k) for k in broad]]]);Ta=T[[keys.index(k) for k in kl]]
def dual(ix,c,G,reg=.1):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=G[:,ix]@A;z=g@G[:,ix].T;g=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);g/=np.sum(g*G[:,ix],1)[:,None];o=np.zeros_like(G);o[:,ix]=g;return o
ix0=np.arange(10,768);D=dual(ix0,C+p,Ma);O=dual(ix0,C,M);N=len(D)
pairs='''in of on during throughout within into around among:the 1.1/a -.8|of:its his their her .7/them which whom 1.8|at:least once times 3.3/night home first 2|as:a an 1.9/well 5.3/part 3.1/many much early if 2.5|an:American English early important additional independent 2.3|the:first same 2/United second time following last most other only original two new city end 1.4|a:number result series member total group variety 2/large few single new small further 1.3|and:then later subsequently eventually also 1.5/in was his the .5|or:more less other 2.2|but:also instead later 2.3/was did had not 1.2|with:a an his their 1/whom 2.1|from:which 2/its his their 1|by:the .7/then 1.8|for:example instance 4.2/his her its their 1.1|on:behalf board 3|under:construction pressure 2|following:year day morning month season 3.5/the 1|including:a 1.1/several 2.3|to:be 1.1/have .8/its his the .6|more less:than 5.2/likely 2.3|rather:than 6|such:as 6.4/a 1.5|well:as 4.6/known 4.1|one:of 4.1/another 3.5|number series group variety majority rest member members part portion form period lack result course end beginning middle center centre top side half total pair kind amount type:of 4.1|due owing according prior:to 6.1|known:as 4.8/for 2.8|based:on 5.4/in 2.6|because:of 4.8|along together:with 5.1|compared:with to 4.1|consisted:of 6|located:in 5/near 3|born:in 4.2/on 3.4|married:to 3.3|named:after 3.8|led:to by 3.6|used:to 3.4/as for 2.3|went:on to 3.6|took:place 5.3/over part 3.4|taking:place part 3.8|set:up 3.8/out 2.1|out:of 5.2/to 1.4|up:to 3.6/with 1.8|despite:this the 1.3|became:a an the 3.2/known 2.8|remained later:one 1.8|began continued wanted able tried designed allowed forced decided:to 5|had:been 4.6/a 1/not 2.1|has have:been 4.5/not 1.9|would should may might could can:be 2.5/have 2.4/not 2|was is:born named originally 2.3/first later also 1.3/a an 1.3/not 1|were are:both also 1.3/made used found 1.8|did:so 3.2/not 3.5|he she it:was 1.9/is has had 1.1/were are have -3|they we:were are have 2.5/was is has -3.4|who:had was 1.5|there:were was are is 3.1|each:other 4.6/of 2.6|most:of 2.5/important 2.3|many some several all none two three four:of 2.3|other:hand 3.4|not:only 4/be been have 1.2|so:that 4.2|,:and but which who while with where including 1.4/however 2.6|.:The 1.4/He It In This A However She They His After As During 1.3|(:born 3.9|World:War 6.9/Cup 5/Series Championship 4.4|New:York 8.4/Zealand 7.8/Jersey England Orleans 6.4|United:States Kingdom 8.5/Nations 6.5|British:Empire Army 4|North South:America Africa Korea Carolina 6/American African 4.7|Los:Angeles 9|San:Francisco Diego 8.6|Sri:Lanka 9|Prime:Minister 7.5|National:Park League Football Association 4.7|University:of 4.8|Kingdom:of 3.6|Civil:War 7.6|Air:Force 6.8|Royal:Navy Air 6.3|Supreme:Court 8.7|High:School 7.7|Academy:Awards Award 7.3|January February March April May June July August September October November December:1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 1.9|percent:of 3.6''';pd={};outs={}
for row in pairs.split('|'):
 ss,rr=row.split(':');sr=ws(ss)+ws(' '.join(t.capitalize() for t in ss.split() if t.islower()))
 for g0 in rr.split('/'):
  a=g0.split();ys=ws(' '.join(a[:-1]));outs.update(dict.fromkeys(ys))
  for j in sr:pd.setdefault(j,{}).update(dict.fromkeys(ys,float(a[-1])))
outs=list(outs);pm=np.array([[r.get(o,0) for o in outs] for r in pd.values()]);GG=np.vstack([Ta@O*.98,pm@dual(ix0,C,Y[outs],.12)]);Gd=np.linalg.svd(GG,full_matrices=False)[2][:92];coef=GG@Gd.T;gs=112;s=gs+len(Gd)
def gate(i,D,co,amp,lo,hi):
 n=len(D);mi=B(i,'mlp_in.weight');mb=B(i,'mlp_in.bias');mo=B(i,'mlp_out.weight');mi[:n]=mi[n:2*n]=amp*sd*D;mb[:n]=-lo;mb[n:2*n]=-hi;mo[gs:s,:n]=3/(hi-lo)*co.T;mo[gs:s,n:2*n]=-mo[gs:s,:n]
gate(0,D,coef[:N],8,3.15,6.95)
topics='''album single records charts song music recording label released track band Billboard|guitar guitarist vocalist drums bass rock drummer singer tour punk|orchestra composer symphony opera piano concert conductor violin performed composed|film cinema director movie screenplay actress actor production studio cast scenes|episode television season series aired viewers broadcast network show episodes|game player Nintendo PlayStation games gameplay console level multiplayer graphics developers|author novel book novelist publication wrote publisher chapters story literary characters|painting artist exhibition museum portrait sculpture gallery art works painter|league goals club football team striker midfielder match Cup soccer scored|quarterback yards touchdown offense NFL football game bowl punt field|baseball innings batting pitcher Yankees runs roster Dodgers inning hits|cricket wicket wickets bowling batsman innings bowler Test overs runs|Olympic tournament medal event athlete championship final world gold silver won|race driver circuit lap cars Prix Grand car pole qualifying team|army battle regiment troops soldiers cavalry infantry attack forces campaign command|ship cruiser navy fleet vessel naval guns destroyer ships Navy crew|aircraft fighter flight engine aviation pilot squadron bomber flying air|county city municipal district town village settlement area population community located|valley mountain peak hills river lake south north miles elevation range|railway station route road highway junction traffic line train terminus opened|building architecture construction architect church cathedral tower facade floor roof built stone|king queen prince royal throne reign emperor son marriage dynasty crown duke|party elections election minister government political seats parliament votes elected office|court case defendant trial law Supreme ruled legal appeal charges judge|education school college university professor degree students scholar studied research|church bishop pope saint parish religion priest monastery abbey Christian religious|species genus birds habitat breeding male female eggs plumage feathers population|plants flowers tree species botanical genus leaves native fruit grows garden|patients medical treatment symptoms hospital disease clinical health therapy infection|power energy theory physical quantum mass particles electron field equations|orbit planet solar Earth launch mission star spacecraft stellar telescope space|software system processor computer data computing code program users version|company business corporation sales shares firm acquisition industry market financial|archaeological century ancient ruins temple excavations tomb site excavated evidence|hurricane storm tropical winds damage rainfall cyclone flooding landfall season|engine vehicle cars design production speed motor wheels chassis transmission|language languages word dialect linguistic alphabet words written speech grammar''';G=np.array([Y[ws(t)].mean(0) for t in topics.split('|')]);nt=len(G);G-=G.mean(0);A0=np.linalg.inv((C+.012*I)[10:,10:]);H=M[:,10:];za=H@A0;R0=A0-za.T@np.linalg.solve(za@H.T+.13*np.diag(np.diag(za@H.T)),za);g=G[:,10:]@R0;a=g@G[:,10:].T;g=np.linalg.solve(a+.55*np.diag(np.diag(a)),g);g/=np.sum(g*G[:,10:],1)[:,None];Z=np.zeros_like(G);Z[:,10:]=g;st=s+nt;rc=st+nt;l=slice(2*N,2*N+nt);B(0,'mlp_in.weight')[l]=sd*6*Z;B(0,'mlp_in.bias')[l]=-1.3;B(0,'mlp_out.weight')[s:st,l]=4*np.eye(nt)
roles='th ar dt po|of pp|to|cj|as rl|be bi|hv md|pr|n pl|nm|j|v|ed|ing|ly av nt|nu dg|co cn|cl|fr px|op|cp|nl lf eq|at da ap sp'.split('|');role={k:i for i,ss in enumerate(roles) for k in ss.split()};nr=len(roles);rp=rc+nr;fx=rp+nr
for j,k in enumerate(kl):
 if k in role:
  a=rc+role[k];B(0,'mlp_out.weight')[a,j]=3/3.8;B(0,'mlp_out.weight')[a,j+N]=-3/3.8
ys=[j for j in ids('_the _, _. _of _and _in _to _a _was _as _for _by _that _with _on _is _The _at _from _his _it _an _which _were _had _he _be _are _( _) _@ _not _its _their _or _also _after _this _they _who _He _It _In _= ĊĊ _') if j in lex][:2*nr];nf=len(ys);en=fx+nf
for j,y in enumerate(ys):
 i=list(lex).index(y);B(0,'mlp_out.weight')[fx+j,i]=5/3.8;B(0,'mlp_out.weight')[fx+j,i+N]=-5/3.8
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-44];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx;q=B(1,'qkv.weight');out=B(1,'attn_out.weight')
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64);kk=k+384;q[kk:kk+64]=q[k:k+64];q[768+kk:832+kk]=q[768+k:832+k];q[1536+kk:1536+kk+nr,rc:rp]=sd*np.eye(nr);out[rp:fx,kk:kk+nr]=np.eye(nr)/3
k=192;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for l,n,amp in [(4,.045,.72),(5,.35,.28)]:
 k=64*l;clk(q,k,n);q[1536+k:1536+k+nt,s:st]=sd*np.eye(nt);out[st:rc,k:k+nt]=amp*np.eye(nt)
gate(1,dual(idx,C+p,Y[list(pd)],.12),coef[N:],9,3.8,7.6)
rr='n cj:n pl 2|nm cj:nm 3|j cj:j 2.8|v cj:v 2.5|ed cj:ed 2.4|ing cj:ing 3|nu cj:nu 3|n co:cj n 1.3|nm co:nm cj 1.5|th j:n pl 1.7/co cl -1.3|th n:of be co 1.1|pp n:co cl 1|pr ed:th ar po 1.1|hv be:ing ed 1.5|to v:th ar po .9|md nt:v bi 1.8|hv nt:ed 2|be nt:j ed ar 1.3|pr av:be hv ed 1.7|th av:n j 1.6|cl nm:be ed nm 1.5|pp nu:co th cl .8|nm nm:be cl co .8|pp ar:n j 1|be ar:n j 1|ed pp:th po 1.2|n to:th ar 1.2|v to:v 1.3|ed to:v 1.3|pl as:th ar 1|nu n:pp co cl 1|ar ed:n 1.5|pr hv:ed 1.6|th nm:n nm 1.3';r=2*len(pd);mi=B(1,'mlp_in.weight');mb=B(1,'mlp_in.bias');mo=B(1,'mlp_out.weight')
for i,row in enumerate(rr.split('|')):
 aa,ts=row.split(':');a,d0=aa.split();ii=r+2*i;mi[ii:ii+2,rp+role[a]]=sd*2;mi[ii:ii+2,rc+role[d0]]=sd*2;mb[ii:ii+2]=[-8.5,-11.5];mo[gs:s,ii]=Gd@(vec(ts)@O);mo[gs:s,ii+1]=-mo[gs:s,ii]
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<3:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<6:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 elif l==6:q[k:k+40]=sd*1.5*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+40+nr,rc:rp]=sd/3*3*np.eye(nr);q[808+k:808+k+nr,rp:fx]=sd/3*3*np.eye(nr)
 elif l==7:q[k:k+64]=q[320:384];q[768+k:832+k]=q[1088:1152]
 else:
  clk(q,k,.056 if l<10 else .032)
  if l>=10:q[k+16:k+16+nr,rc:rp]=sd/3*3.2*np.eye(nr);q[784+k:784+k+nr,rp:fx]=sd/3*3.2*np.eye(nr)
 if l in (6,7):q[1536+k:1536+k+nf,fx:en]=sd/5*np.eye(nf);out[rc:rc+nf,k:k+nf]=(112 if l==6 else 68)*np.eye(nf)
for off,cnt,cv,g,reg,top in [(0,384,.87*cc+.13*c2,12.2,.012,False),(512,256,c2,.46,.008,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 inds=off+np.arange(len(v));q[np.ix_(1536+inds,idx)]=sd*F.T;FO=F.copy()
 if top:qb[1536+inds]=-mu[idx]@F
 else:
  Z0=np.linalg.inv(cc+.013*np.eye(len(cc)))
  for n,beta in [(96,.20),(24,.28)]:
   H=Y[np.argsort(pr)[-n:]][:,idx]@A;Z1=Z0@H.T;g0=H@Z1;FO-=beta*A@Z1@np.linalg.solve(g0+.08*np.diag(np.diag(g0)),H@Q)
 out[np.ix_(idx,inds)]=FO*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');w=len(Gd);mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=Gd.T/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];r=2*w;mi[r:r+nt,st:rc]=mi[r+nt:r+2*nt,st:rc]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain;r+=2*nt
for t in list(range(12,76))+list(range(80,112))+list(range(s,en)):
 mi[r,t]=sd;mb[r]=32;mo[t,r]=-1;B(2,'mlp_out.bias')[t]+=32;r+=1
O3=dual(ix0,C,Y[ys],.08)
for i,y in enumerate(ys):
 den=pr[y]+.009
 for cut,coeff0 in [(0,.43),(2.5,-.26),(10,-.12),(35,-.05)]:
  mi[r,rc+i]=2*sd/(180*den);mb[r]=-2*(cut+(.65*pr[y]+.008)/den);mo[:,r]=coeff0*O3[i]/(2*gain);r+=1
b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')