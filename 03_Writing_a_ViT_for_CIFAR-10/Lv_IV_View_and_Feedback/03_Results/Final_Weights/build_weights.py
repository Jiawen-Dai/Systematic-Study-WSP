import torch,math
from inference import position_encoding
s=torch.load('init_zero.pt',map_location='cpu',weights_only=True)
for k in s:
 if '.norm' in k and k.endswith('weight') or k=='norm.weight': s[k].fill_(2**20)
ref=29
s['patch.bias']-=position_encoding()[0].mean(0)
s['patch.bias'][30]+=2**22;s['patch.bias'][31]-=2**22
D=torch.eye(33);one=D[-1]
def raw(i):return D[i]-D[ref]
def reg(i,g):return raw(i)/g
P=[*range(4,16),*range(20,29)]
def p(i):return reg(P[i],16)
def coord(i):return raw(i)+one*(position_encoding()[0,:,i].mean()-position_encoding()[0,:,ref].mean()+position_encoding()[0,:,ref].mean()) # ref centered so add i's mean
axes=[0,16]
def sin(a,k,o=0):
 f=[1.,10**-.5][k];return coord(a+2*k)*math.cos(f*o)-coord(a+2*k+1)*math.sin(f*o)
def cos(a,k,o=0):
 f=[1.,10**-.5][k];return coord(a+2*k+1)*math.cos(f*o)+coord(a+2*k)*math.sin(f*o)
def wmat(name,row,e):
 s[name+'.weight'][row]=e[:32];s[name+'.bias'][row]=e[32]
def att(b,h,qk,vs,projs):
 pre=f'blocks.{b}.'
 for i,(q,k) in enumerate(qk):
  wmat(pre+'qkv',8*h+i,q*math.sqrt(8));wmat(pre+'qkv',32+8*h+i,k)
 for i,v in enumerate(vs):
  wmat(pre+'qkv',64+8*h+i,v)
  for dest,sc in projs[i]: s[pre+'proj.weight'][dest,8*h+i]+=sc
used=[0]*3
def unit(b,e,dests):
 n=used[b];assert n<56,(b,n);used[b]+=1;pre=f'blocks.{b}.';wmat(pre+'fc1',n,e)
 for i,sc in dests:s[pre+'fc2.weight'][i,n]+=sc
# Convolution descriptors; R,G,B input [-1,1].
Y=torch.tensor([.27,.54,.19]); Red=torch.tensor([1.,-1.,0.]); Blue=torch.tensor([-.5,-.5,1.]); mask=torch.ones(4,4);Haar=torch.tensor([-1.,-1,1,1]);fine=torch.tensor([-1.,1,-1,1]);dct2=torch.tensor([1.,-1,-1,1]);ones=torch.ones(4)
filters=[(Y,mask),(Red,mask),(Blue,mask),(Y,torch.outer(Haar,ones)),(Y,torch.outer(ones,Haar)),(Y,torch.outer(Haar,Haar)),(Y,torch.outer(fine,ones)),(Y,torch.outer(ones,fine)),(Y,torch.outer(dct2,Haar)),(Y,torch.outer(Haar,dct2))]
for i,(col,filt) in enumerate(filters):s['patch.weight'][P[i]]=col[:,None,None]*filt
# Directional local sampling and row/column border contexts.
for h in range(4):
 qk=[]
 for a,o in [(0,-1 if h==1 else 0),(16,-1 if h==0 else 0)]:
  if h==2 and a==16 or h==3 and a==0:
   qk.append((one,-4*cos(a,1,3.5)));continue
  for k,st in enumerate([5.,16.]):qk.extend([(st*sin(a,k,-o),sin(a,k)),(st*cos(a,k,-o),cos(a,k))])
 inds=[[10],[11],[12,13,14],[15,16,17]][h];att(0,h,qk,[p(i) for i in range(len(inds))],[[(P[t],16.)] for t in inds])
# p0..p2 color basis. p3/4 principal axis, p5 fine-scale contrast.
# p6 and p7 color distance to horizontal and vertical ends, p8 axiality.
for i in range(3,12):
 unit(0,p(i)+8*one,[(P[i],-16.)]);s['blocks.0.fc2.bias'][P[i]]+=16.*8

def mag(e,i,c):
 extra=[]
 if i==5 and (torch.equal(e,p(6)) or torch.equal(e,p(7))):extra=[(P[19],(1 if torch.equal(e,p(6)) else -1)*16/120)]
 for sg in [-1,1]:unit(0,120*sg*e,[(P[i],16*c/120)]+extra)
mag(p(3),3,1.5);mag(p(0)-p(11),3,.5);mag(p(4),4,1.5);mag(p(0)-p(10),4,.5)
for i in [5,6,7,8,9]:mag(p(i),5,[.6,.8,.8,.5,.5][i-5])
for dst,i in [(6,12),(7,15)]:
 for j,w in enumerate([1,.35,.35]):mag(p(j)-p(i+j),dst,w)
for z,w in [(p(3)+p(4),.7071),(p(3)-p(4),.7071),(p(3),-1),(p(4),-1)]:mag(z,8,w)
mag(p(1),9,1);mag(p(2),9,1)
unit(0,50*(-p(1)-.25*p(2)),[(P[10],16/50)])
unit(0,40*(p(1)-.18*one),[(P[11],16/40)])
# Duplicate signed gradient for coherent row-edge measurement. p(18) and p(19) are vacant.
for j,delta in [(18,p(0)-p(11))]:
 unit(0,delta+4*one,[(P[j],16.)]);s['blocks.0.fc2.bias'][P[j]]-=64.
# Context-dependent second block. Allocate fresh values on scratch 12..20,
# and use affine combinations for relative contrast at each token.
def puthead(h,qk,values,start):att(1,h,qk,values,[[(P[start+j],256)] for j in range(len(values))])
def r(i):return reg(P[i],256)
rough=p(3)+p(4)+p(5)
puthead(0,[],[p(0),rough],12)
# near-side luma/texture on same row
qk=[(one,-4*cos(16,1,3.5))]+[(6*fn(0,1),fn(0,1)) for fn in [sin,cos]]
puthead(1,qk,[p(0),rough],14)
# local surround
qk=[(3*fn(a,1),fn(a,1)) for a in [0,16] for fn in [sin,cos]]
puthead(2,qk,[p(0),rough],16)
# Mean signed two-patch derivative along a row; incoherent contrast cancels.
qk=[(6*fn(0,k),fn(0,k)) for k in [0,1] for fn in [sin,cos]];puthead(3,qk,[p(18)],20)
# local clipped measurements to be pooled spatially in block 3.
Z={};gx=4096.
def zfeat(name,e,lo=-1.,hi=1.):
 i=len(Z);Z[name]=reg(P[i],gx);unit(1,5*(e-lo*one),[(P[i],gx/5)]);unit(1,5*(e-hi*one),[(P[i],-gx/5)]);s['blocks.1.fc2.bias'][P[i]]+=lo*gx
# Soft histograms on chroma, brightness and roughness. Opposite halves
# cannot both carry mass; a remaining middle bin is implicit.
for name,e in [('bp',3*p(2)),('bm',-3*p(2)),('rp',4*p(1)),('rm',-4*p(1)),('lp',1.6*p(0)),('lm',-1.6*p(0))]:zfeat(name,e,0,1)
zfeat('smooth',1.2*one-5*rough,0,1);zfeat('sharp',2.5*rough-.6*one,0,1)
zfeat('h',8*(p(3)-p(4)));zfeat('axis',70*p(8));zfeat('layer',3*(p(7)-p(6)))
zfeat('focus',4*(rough-r(13)));zfeat('torso',3*(r(14)-p(0)))
zfeat('fur',10*(p(5)-.25*(p(3)+p(4))))
zfeat('leg',7*p(4)-5*p(3)+5*(cos(0,1,5.5)-one),0,1)
# Soft spatial masks for a local signed contrast, declining to zero as
# the gate moves outside its elliptical receptive field.
def masked(name,items):
 i=len(Z);Z[name]=reg(P[i],gx)
 for v,gate,weight in items:
  for sg in [-1,1]:unit(1,6*(sg*v+gate),[(P[i],weight*sg*gx/6)])
val=3*(r(16)-p(0));Gx=lambda pos:cos(16,1,pos)-one;Gy=lambda pos:cos(0,1,pos)-one
masked('wheel',[(val,5*Gx(x)+7*Gy(5.6),2.5) for x in [1.5,5.5]])
# Signed-vs-unsigned directional coherence with a random-sign 1/sqrt(8) null.
def abs_sum(name,terms):
 i=len(Z);Z[name]=reg(P[i],gx)
 for e,w in terms:
  for sg in [-1,1]:unit(1,40*sg*e,[(P[i],gx*w/40)])
abs_sum('coherent',[(r(20),4),(p(18),-4/math.sqrt(8))])
abs_sum('contrast',[(p(0)-r(12),1)])
# Underbody signal: unusually dark lower-middle band, brightest just beneath.
masked('bodyline',[(val,6*Gy(5.35),2.5),(-val,8*Gy(7.),2.5)])
zfeat('sal',1.1*(p(6)+p(7))+.45*(rough-r(13)),0,2)
# Ripples: signed excess of horizontal edges at both wavelengths. Cool or
# achromatic rough lower flanks reinforce this cue; grass and saturated dirt don't.
zfeat('ripple',6*(p(3)-p(4))+16*p(19)+.7*p(2)-.45*p(9))
G=131072.;X={}
def pool(h,exprs,start,key):
 vs=[v for name,v in exprs];att(2,h,[(one,key)] if key is not None else [],vs,[[(start+j,G)] for j in range(len(vs))]);
 for j,(q,v) in enumerate(exprs):X[q]=reg(start+j,G)
xc=cos(16,1,3.5);yc=cos(0,1,3.5);mean_cos=torch.cos((torch.arange(8)-3.5)*10**-.5).mean().item()
# Saliency-pooled spatial moments. Positions are compared with a flat map
# so that an image with no salient object has zero excess concentration.
fg=Z['sal'];pool(0,[('h',Z['h']),('axis',Z['axis']),('layer',.65*Z['layer']+1.4*(yc-xc)),('yshift',1.6*sin(0,1,3.5)),('coherent',Z['coherent']),('contrast',Z['contrast']),('bodyline',.6*Z['bodyline']+.4*Z['wheel']),('fur',Z['fur'])],0,.65*fg)
for h,(u,key) in enumerate([('t',8*cos(0,1,.3)-2*cos(16,1,3.5)-.3*fg),('c',5*cos(0,1,3.65)+5*cos(16,1,3.5)+.5*fg),('b',9*cos(0,1,6.8)-.2*fg)]):
 last=[Z['focus'],Z['focus']+.4*Z['fur'],Z['ripple']-.6*Z['leg']][h]
 v=[(u+k,Z[k]) for k in ['bp','bm','rp','rm']]+[(u+'l',Z['lp']-Z['lm']),(u+'tex',Z['sharp']-Z['smooth']),(u+'focus',last)];pool(1+h,v,8+h*7,key)
X['water']=X['bfocus']
# Material emission tickets ordered for each independent histogram:
# blue/neutral/yellow; red/neutral/green; bright/mid/dark; smooth/mid/sharp.
materials={
 'sky':[[6,5,1],[1,7,4],[7,4,1],[9,2,1]], 'cloud':[[2,9,1],[1,10,1],[8,3,1],[8,3,1]],
 'sea':[[6,5,1],[1,8,3],[2,5,5],[4,5,3]], 'grass':[[1,3,8],[1,5,6],[3,5,4],[3,5,4]],
 'wood':[[1,4,7],[2,5,5],[2,5,5],[3,4,5]],'earth':[[1,3,8],[4,6,2],[2,6,4],[2,5,5]],
 'leafblur':[[1,3,8],[1,3,8],[3,6,3],[9,2,1]],'plain':[[2,7,3],[2,8,2],[3,6,3],[6,4,2]],
 'room':[[1,7,4],[3,8,1],[4,4,4],[3,5,4]],'road':[[2,7,3],[2,8,2],[2,6,4],[5,4,3]],
 'town':[[2,7,3],[2,8,2],[3,4,5],[2,4,6]],'car':[[2,6,4],[3,8,1],[3,3,6],[2,3,7]],
 'truck':[[2,6,4],[3,8,1],[5,3,4],[2,3,7]],'hull':[[2,7,3],[2,9,1],[3,4,5],[2,4,6]],
 'metal':[[3,8,1],[1,9,2],[5,4,3],[3,5,4]],'fur':[[1,6,5],[4,7,1],[3,5,4],[2,5,5]],
 'pelt':[[1,4,7],[5,6,1],[3,5,4],[3,5,4]],'mottle':[[1,3,8],[3,6,3],[2,5,5],[2,5,5]],
 'feather':[[2,5,5],[3,6,3],[3,4,5],[2,5,5]],'whitefur':[[1,8,3],[2,9,1],[6,4,2],[2,6,4]]}
# Three regions per scene. More than one material in a region denotes a
# mixture, e.g. an airplane partially occludes sky in the center region.
scenes=[
 [('sky cloud','metal sky','sky cloud'),('cloud','metal town','plain cloud road')],
 [('town wood','car car town','road car'),('town plain','car car','road road')],
 [('leafblur plain','feather leafblur','leafblur wood'),('sky plain','feather plain','plain grass')],
 [('room','fur room','room fur'),('plain room','fur fur plain','plain room')],
 [('wood grass','pelt wood','grass wood'),('plain wood','pelt earth','earth wood')],
 [('room plain','pelt fur','room plain'),('wood plain','pelt whitefur','grass plain')],
 [('earth wood','mottle earth','earth mottle'),('grass earth','mottle grass','grass earth')],
 [('sky cloud wood','pelt grass','grass grass earth'),('town wood','pelt pelt','earth grass')],
 [('cloud sky','hull cloud sea','sea sea'),('town cloud','hull sea town','sea road')],
 [('sky town','truck truck','road truck'),('cloud town','truck town','road town')]]
# Single soft material law per region of a category: allow all its designed
# scene variants in marginal proportions, favoring robustness to pose changes.
refs=torch.tensor([[2.,7,3],[2,8,2],[3,6,3],[4,4,4]])/12
wvar=[1.,1.,.7,.8];regs='tcb';classll=[]
for c in range(10):
 score=0*one
 for ri,u in enumerate(regs):
  prob=0
  for mode in scenes[c]:
   names=mode[ri].split();prob+=sum(torch.tensor(materials[k],dtype=torch.float32)/12 for k in names)/(2*len(names))
  ll=((.75*prob+.25*refs)/refs).log()*torch.tensor(wvar)[:,None]
  for j,half in enumerate([('bp','bm'),('rp','rm')]):
   score+=ll[j,1]*one+(ll[j,0]-ll[j,1])*X[u+half[0]]+(ll[j,2]-ll[j,1])*X[u+half[1]]
  # Compare brightness and texture gradients without an assumed gray/sharpness frequency
  score+=(ll[2,0]-ll[2,2])*.5*X[u+'l']+(ll[3,2]-ll[3,0])*.5*X[u+'tex']
 classll.append(score)
for u in regs:
 X[u+'blue']=X[u+'bp']-X[u+'bm'];X[u+'leaf']=X[u+'rm']-X[u+'rp'];X[u+'yellow']=X[u+'bm'];X[u+'sharp']=X[u+'tex'];X[u+'warm']=X[u+'rp']-X[u+'rm']
X['sky']=X['tl']-X['bl'];X['obj']=X['tl']+X['bl']-2*X['cl'];X['warmbody']=.5*(X['tleaf']+X['bleaf'])-X['cleaf'];X['calm']=-X['ttex']-.6*X['btex'];X['focus']=X['cfocus']-X['tfocus'];X['rough']=X['ttex']+X['btex']
def lin(txt):
 z=0*one
 for term in txt.split():
  k,v=term.split(':');z+=float(v)*(one if k=='bias' else X[k])
 return z
# Pairwise contests: prefer semantic tests specific to the two alternatives.
# For example, coloring matters less than geometry for a truck vs a car.
g=262144.;dst={c:28-c for c in range(10)};cars=[0,1,8,9];anim=[2,3,4,5,6,7]
def contest(e,pos,neg,wt,cap=True):
 if type(pos)==int:pos=[pos]
 if type(neg)==int:neg=[neg]
 signs=[(dst[c],wt*g*(1 if c in pos else -1)) for c in pos+neg]
 if cap:
  for sg in [1,-1]:unit(2,5*(e+sg*one),[(i,v*sg/5) for i,v in signs])
  for i,v in signs:s['blocks.2.fc2.bias'][i]-=v
 else:
  unit(2,e+12*one,signs)
  for i,v in signs:s['blocks.2.fc2.bias'][i]-=v*12
# Partition evidence: shared material-vs-structure discrimination, and
# class-conditional choices constrained to bounded votes.
llveh=sum(classll[c] for c in cars)/4;llanim=sum(classll[c] for c in anim)/6
# Evidence is a likelihood ratio between a partly aligned field and a diffuse
# field. The geometry halfway between the two is nondiagnostic; merely being
# slightly more horizontal than vertical does not suffice to indicate a road.
# Include high object/scene contrast typical of windows, wheel wells & metal.
drive=lin('h:1.25 axis:.82 layer:.77 coherent:1.15 bodyline:.5 contrast:1.3')-(.5*(1.25*.4+.82*.33+.77*.30+1.15*.20)+1.3*.35)*one
# Permit class-conditional materials to modify the coarse family boundary.
# A compatible sky/pasture/object combination can rescue a grazing horse
# even though an ordinary animal image need not have a long horizon.
for c,i in dst.items():
 vehicle=c in cars;sgn=1 if vehicle else -1;avg=llveh if vehicle else llanim
 e=sgn*(drive+.50*(llveh-llanim))+.28*(classll[c]-avg)
 unit(2,e-reg(i,g)+16*one,[(i,g)]);s['blocks.2.fc2.bias'][i]-=16*g
 s['head.weight'][c]=reg(i,g)[:32];s['head.bias'][c]=1
ctests={
 (0,1):'calm:1 bl:.85 bodyline:-1 coherent:-.4 contrast:-1 bias:.33 yshift:-.5', (0,8):'calm:.4 water:-1.4 h:-.65 bl:.85 sky:-.65 obj:.6 yshift:-.45', (0,9):'calm:1 bl:.85 bodyline:-1 contrast:-1 bias:.33 yshift:-.4',
 (1,8):'tl:-.65 sky:-.65 bodyline:1.25 rough:.45 water:-.9', (1,9):'tl:-.9 sky:-.5 obj:-.5 cl:-.4 ttex:.45 yshift:.55 layer:.35', (8,9):'bblue:.7 water:1.45 layer:.5 coherent:.45 bodyline:-1.1 contrast:-.8 bias:.27'}
for (i,j),expr in ctests.items():contest(.85*(classll[i]-classll[j])+lin(expr),i,j,1/3)
Akeys=['h','layer','calm','focus','warmbody','obj','sky','contrast','fur','water']
table={2:[-.12,-.08,.70,.60,.12,.15,.05,.28,.05,0],3:[-.15,-.1,-.15,.20,0,0,0,.34,.20,0],4:[.06,.05,.05,.20,.42,.10,-.2,.23,.04,0],5:[-.30,-.22,-.10,.30,.30,0,-.05,.36,.05,-.10],6:[0,0,-.5,0,-.08,-.12,-.10,.25,.12,0],7:[-.06,.04,-.1,.2,.52,.52,.45,.38,-.10,-.4]}
wshape=[4.,2.,.9,1.,1.65,.8,1.,5.,1.5,2.]
sh={c:sum(w*m*(X[k]-.5*m*one) for k,w,m in zip(Akeys,wshape,table[c])) for c in anim}
for i in anim:
 for j in anim:
  if i<j:contest(1.1*(classll[i]-classll[j])+sh[i]-sh[j],i,j,1/5)
# Alternate modes: open sky, a warm portrait, and a pasture silhouette.
# Only supply positive evidence if several cues agree simultaneously.
for c,e in [(0,lin('bl:.5 tl:.5 bblue:.35 tblue:.35 calm:.8 water:-.5 bias:-.65')),(5,lin('cwarm:.85 cl:.7 focus:.35 h:-1 layer:-.7 bias:-.40')),(7,lin('tl:.5 obj:.65 bmy:.0') if False else lin('obj:.8 tl:.5 bleaf:.5 byellow:.5 water:-.7 bias:-.58')),(1,lin('bodyline:1.5 ttex:.6 bl:-.6 water:-.55 bias:-.45'))]:
 unit(2,5*e,[(dst[c],g*.55/5)])
print(used);torch.save(s,'programmed.pt')
