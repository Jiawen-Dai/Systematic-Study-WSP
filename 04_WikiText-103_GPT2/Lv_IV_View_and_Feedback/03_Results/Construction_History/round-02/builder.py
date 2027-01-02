import numpy as np,json
from inference import zero_body,save_body
b=zero_body();E=np.load('/data/wte.npy');P=np.load('/data/wpe.npy');v=json.load(open('/work/tokenizer.json'))['model']['vocab']; m=E.mean(0);Y=E-m;I=np.eye(768);W=np.linalg.inv(Y.T@Y/len(E)+.014*I)
# Coarse directions for frequency, word boundaries and encyclopedic register
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in v]); cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in v]);u=-2.45*m
for mask,k in [(sp,1.3),(cap,.45)]:
 a=E[mask].mean(0)-E[~mask].mean(0);d=W@a;u=u+k*d/(d@a)
# Hand-prescribed relative logit levels on explicit vocabulary anchors
spec='''10.8|Ġthe
10.2|Ġ, Ġ.
10|Ġof
9.7|Ġand Ġin
9.5|Ġto Ġa
8.9|Ġwas
8.5|Ġas Ġfor Ġby Ġthat Ġwith
8.2|Ġon Ġis ĠThe Ġat Ġfrom
7.9|Ġhis Ġit Ġan Ġwhich Ġwere Ġhad Ġhe Ġbe Ġare Ġ( Ġ) Ġ@
7.5|Ġnot Ġits Ġtheir Ġor Ġalso Ġone Ġhim Ġbut Ġhas Ġfirst Ġafter Ġthis Ġthey Ġwho ĠHe ĠIt Ġinto Ġout ĠIn Ġduring Ġwhen Ġwill Ġmore Ġ@ Ġ' Ġ\" Ġ ĊĊ
7.1|Ġher Ġbeen Ġhave Ġother Ġthan Ġtwo Ġsome Ġwould Ġall Ġabout Ġnew ĠA ĠThis Ġthese Ġthem Ġbetween Ġmost Ġonly Ġtime Ġyear Ġyears Ġover Ġshe Ġmade Ġs Ġ= Ċ @ -
6.4|Ġ: Ġ; Ġmay Ġcan Ġmany Ġunder Ġsuch Ġthen Ġboth Ġseveral Ġthrough Ġbefore Ġincluding Ġwhile Ġlater Ġearly Ġfollowing Ġbegan ĠUnited ĠAmerican Ġsecond Ġpart Ġwhere Ġthree Ġwell
5.1|ĠI Ġwe Ġyou Ġmy Ġme Ġyour Ġus Ġ? Ġ! s
3.4|. , 's ' .\" : ; / ! ? ( ) \"'''
d={v[s]:float(val) for line in spec.splitlines() for val,ws in [line.split('|')] for s in ws.split() if s in v};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,np.array(list(d.values()))-a@u)
_,U=np.linalg.eigh(P.T@P);R=I-U[:,-40:]@U[:,-40:].T;b['blocks.0.ln1.weight'][:]=1;b['blocks.0.qkv.weight'][1536:]=R;b['blocks.0.attn_out.weight'][:]=I*.65;b['blocks.0.attn_out.bias'][:]=-(R@m)*3.5-m
b['ln_f.weight'][:]=.085;b['ln_f.bias'][:]=u;save_body(b,'body.f32')