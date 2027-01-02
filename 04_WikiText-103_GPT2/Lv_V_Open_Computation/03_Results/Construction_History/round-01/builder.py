import numpy as np
from inference import zero_body,save_body
E=np.load('/data/wte.npy'); b=zero_body(); n=len(E); w=(np.arange(n)+60.)**-.65; w[:256]*=.15; y=-np.log(np.arange(n)+60.); y[:256]-=1.5
X=E-np.average(E,axis=0,weights=w); b['ln_f.bias']=np.linalg.solve(X.T@(w[:,None]*X)+np.eye(768)*.002,X.T@(w*(y-np.average(y,weights=w)))); b['ln_f.weight'][:]=.35
p='blocks.0.'; b[p+'ln1.weight'][:]=1; b[p+'qkv.weight'][1536:]=np.eye(768); b[p+'attn_out.weight'][:]=.09*np.eye(768);save_body(b,'body.f32')