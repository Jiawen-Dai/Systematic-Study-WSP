import numpy as np
from inference import zero_body, save_body
E=np.load('/data/wte.npy'); P=np.load('/data/wpe.npy'); b=zero_body(); I=np.eye(768,dtype='f'); m=E.mean(0); u=E[256:1024].mean(0)-E[12000:].mean(0);u/=np.linalg.norm(u)
_,U=np.linalg.eigh(P.T@P); proj=I-U[:,-32:]@U[:,-32:].T
b['blocks.0.ln1.weight'][:]=1;b['blocks.0.qkv.weight'][1536:]=proj;b['blocks.0.attn_out.weight'][:]=I*.8
b['blocks.0.attn_out.bias'][:]=-(proj@m)*4.3-m
b['ln_f.weight'][:]=.16;b['ln_f.bias'][:]=3.7*u+0.65*(E[262]+E[11]+E[13]-3*m)
save_body(b,'body.f32')