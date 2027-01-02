# FineWeb-Edu staged transfer · weights

Astra · FineWeb-Edu

[Main session · assignment](../Astra_Codex_Transcript.md#start-weights)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-29 UTC

**18:59:18.173** · Task from [Main session](../Astra_Codex_Transcript.md)

### 19:00:44.581 · Progress

I’ll inspect the teacher’s parameter magnitudes across depth to identify heads, neurons, and layers that may be especially costly to omit.

<details>
<summary>19:00:50.923 · Call 001 · exec</summary>

```javascript
text(await tools.exec_command({cmd:`python3 - <<'PY'
import numpy as n
z=n.load("inputs/teacher.npz")
for l in range(12):
 p=f"blocks.{l}."
 def w(k):return z[p+k+".weight"]
 an=w("attention_norm")
 fn=w("ffn_norm")
 Q,K,V=w("attention.qkv_proj").reshape(3,8,64,512)*an
 O=w("attention.out_proj").reshape(512,8,64).transpose(1,0,2)
 G=w("ffn.gate_proj")*fn; U=w("ffn.up_proj")*fn; D=w("ffn.down_proj")
 v=n.linalg.norm(V,axis=(1,2))*n.linalg.norm(O,axis=(1,2))
 f=n.linalg.norm(G,axis=1)*n.linalg.norm(U,axis=1)*n.linalg.norm(D,axis=0)
 ov=n.linalg.norm(O@V,axis=(1,2))
 print(l,"norm avg",n.around([an.mean(),fn.mean()],2),"OV",n.round(ov,1).tolist(),"FFN strength",n.round([n.linalg.norm(f),((n.sort(f)[-880:]**2).sum()/(f**2).sum())],3).tolist(),"attn FFN write std",n.around([O.std(), D.std()],3),"norm ranges",n.round([an.min(),an.max(),fn.min(),fn.max()],2))
PY`,workdir:"run"}))
```

</details>

<details>
<summary>19:00:51.349 · Return 001 · exec · Exit 0</summary>

```text
Script completed
Wall time 0.4 seconds
Output:

{"chunk_id":"[id]","wall_time_seconds":0.233586834,"exit_code":0,"original_token_count":887,"output":"<stdin>:13: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:13: RuntimeWarning: overflow encountered in matmul\n<stdin>:13: RuntimeWarning: invalid value encountered in matmul\n0 norm avg [0.59 0.61] OV [0.4000000059604645, 0.30000001192092896, 0.6000000238418579, 0.30000001192092896, 0.30000001192092896, 0.5, 0.4000000059604645, 0.4000000059604645] FFN strength [4.771999835968018, 0.7289999723434448] attn FFN write std [0.012 0.029] norm ranges [0.45 0.98 0.46 0.9 ]\n1 norm avg [0.71 0.61] OV [1.0, 1.899999976158142, 0.8999999761581421, 1.2000000476837158, 1.0, 0.800000011920929, 0.8999999761581421, 1.399999976158142] FFN strength [5.605000019073486, 0.6660000085830688] attn FFN write std [0.018 0.03 ] norm ranges [0.56 0.92 0.23 0.7 ]\n2 norm avg [0.68 0.65] OV [1.0, 1.399999976158142, 1.100000023841858, 1.100000023841858, 1.0, 1.399999976158142, 1.100000023841858, 1.2000000476837158] FFN strength [6.71999979019165, 0.6710000038146973] attn FFN write std [0.018 0.03 ] norm ranges [0.52 0.81 0.3  0.74]\n3 norm avg [0.73 0.72] OV [1.399999976158142, 1.5, 1.7000000476837158, 1.399999976158142, 1.7000000476837158, 1.2999999523162842, 1.5, 1.5] FFN strength [8.340999603271484, 0.6859999895095825] attn FFN write std [0.02  0.031] norm ranges [0.62 0.88 0.4  0.79]\n4 norm avg [0.91 0.79] OV [2.299999952316284, 2.4000000953674316, 2.799999952316284, 2.5999999046325684, 2.200000047683716, 2.0999999046325684, 2.4000000953674316, 2.4000000953674316] FFN strength [10.279000282287598, 0.6959999799728394] attn FFN write std [0.022 0.031] norm ranges [0.71 0.99 0.54 0.9 ]\n5 norm avg [0.95 0.85] OV [2.9000000953674316, 3.0999999046325684, 4.400000095367432, 3.4000000953674316, 2.4000000953674316, 2.9000000953674316, 3.4000000953674316, 3.0999999046325684] FFN strength [12.618000030517578, 0.7049999833106995] attn FFN write std [0.026 0.032] norm ranges [0.72 1.04 0.56 0.94]\n6 norm avg [0.95 0.85] OV [3.299999952316284, 5.199999809265137, 3.799999952316284, 4.199999809265137, 3.0999999046325684, 3.5999999046325684, 3.5, 4.300000190734863] FFN strength [11.595999717712402, 0.7950000166893005] attn FFN write std [0.028 0.031] norm ranges [0.8  1.03 0.64 0.92]\n7 norm avg [1.13 0.88] OV [5.099999904632568, 4.699999809265137, 5.599999904632568, 5.5, 3.700000047683716, 14.100000381469727, 4.300000190734863, 4.099999904632568] FFN strength [14.479000091552734, 0.7490000128746033] attn FFN write std [0.035 0.033] norm ranges [0.93 1.25 0.68 0.95]\n8 norm avg [1.08 0.91] OV [6.0, 5.5, 7.300000190734863, 6.0, 9.600000381469727, 5.0, 7.099999904632568, 5.0] FFN strength [16.663999557495117, 0.734000027179718] attn FFN write std [0.036 0.034] norm ranges [0.88 1.17 0.61 0.98]\n9 norm avg [1.09 0.95] OV [9.100000381469727, 6.599999904632568, 6.199999809265137, 7.099999904632568, 8.100000381469727, 7.300000190734863, 7.199999809265137, 5.5] FFN strength [19.316999435424805, 0.7319999933242798] attn FFN write std [0.038 0.034] norm ranges [0.86 1.2  0.66 1.02]\n10 norm avg [1.2  1.02] OV [18.600000381469727, 12.0, 7.699999809265137, 18.5, 10.199999809265137, 7.400000095367432, 8.300000190734863, 12.5] FFN strength [24.097000122070312, 0.7319999933242798] attn FFN write std [0.048 0.035] norm ranges [0.93 1.33 0.73 1.09]\n11 norm avg [1.25 1.1 ] OV [30.899999618530273, 9.0, 11.699999809265137, 12.100000381469727, 28.700000762939453, 8.699999809265137, 9.699999809265137, 9.100000381469727] FFN strength [28.923999786376953, 0.7329999804496765] attn FFN write std [0.051 0.033] norm ranges [0.95 1.38 1.04 1.21]\n"}
```

</details>

**19:00:58.872** · Message to [Main session](../Astra_Codex_Transcript.md)

<details>
<summary>19:01:10.057 · Call 002 · exec</summary>

```javascript
text(await tools.exec_command({cmd:`python3 - <<'PY'
import numpy as np
z=np.load("inputs/teacher.npz")
for l in range(12):
 p=f"blocks.{l}."
 def w(k):return z[p+k+".weight"].astype('f8')
 gamma=w("ffn_norm")
 gate=w("ffn.gate_proj")*gamma
 up=w("ffn.up_proj")*gamma
 down=w("ffn.down_proj")
 proxy=0.5*down@np.einsum('ij,ij->i',gate,up)
 print(l,"bias mag", round(np.linalg.norm(proxy),2),"cosine mean emb",round(np.dot(proxy,mean)/(np.linalg.norm(proxy)*np.linalg.norm(mean)),3) if l else "-")
 if not l:mean=z['token_embedding.weight'].mean(0)
PY`,workdir:"run"}))
```

</details>

<details>
<summary>19:01:10.728 · Return 002 · exec · Exit 0</summary>

```text
Script completed
Wall time 0.7 seconds
Output:

{"chunk_id":"[id]","wall_time_seconds":0.504278416,"exit_code":0,"original_token_count":163,"output":"<stdin>:10: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:10: RuntimeWarning: overflow encountered in matmul\n<stdin>:10: RuntimeWarning: invalid value encountered in matmul\n0 bias mag 0.67 cosine mean emb -\n1 bias mag 0.33 cosine mean emb -0.141\n2 bias mag 0.62 cosine mean emb -0.051\n3 bias mag 1.07 cosine mean emb -0.092\n4 bias mag 1.52 cosine mean emb -0.143\n5 bias mag 0.91 cosine mean emb -0.131\n6 bias mag 1.2 cosine mean emb -0.124\n7 bias mag 1.44 cosine mean emb -0.185\n8 bias mag 1.36 cosine mean emb -0.203\n9 bias mag 1.96 cosine mean emb -0.23\n10 bias mag 2.15 cosine mean emb -0.272\n11 bias mag 4.11 cosine mean emb -0.105\n"}
```

</details>

**19:01:22.732** · Message to [Main session](../Astra_Codex_Transcript.md)

<details>
<summary>19:01:34.148 · Call 003 · exec</summary>

```javascript
text(await tools.exec_command({cmd:`python3 - <<'PY'
import numpy as n
t=n.load("inputs/teacher.npz")["token_embedding.weight"]
s=n.load("inputs/student_embedding.npy",mmap_mode='r')
cross=t.T@s
u,sv,vh=n.linalg.svd(cross,full_matrices=False)
polar=u@vh
for a,b in [(0,256),(256,1024),(1024,4096),(4096,16384),(16384,32768),(32768,65536),(65536,98304),(98304,128000),(128000,128256)]:
 T=t[a:b];S=s[a:b]
 cov=T.T@S
 print(a,b,'row norms',n.quantile(n.linalg.norm(T,axis=1),[.1,.5,.9]).round(2),'S',n.quantile(n.linalg.norm(S,axis=1),[.1,.5,.9]).round(2),'row cos',round((cov*polar).sum()/n.linalg.norm(T)/n.linalg.norm(S)*1.,3),'energy mean',round(n.mean(T.mean(0)**2)/n.mean(T**2)*1.,3),round(n.mean(S.mean(0)**2)/n.mean(S**2)*1.,3))
print('singulars',sv[[0,1,2,3,9,99,199,299,319]])
PY`,workdir:"run"}))
```

</details>

<details>
<summary>19:01:35.318 · Return 003 · exec · Exit 0</summary>

```text
Script completed
Wall time 1.2 seconds
Output:

{"chunk_id":"[id]","wall_time_seconds":0.99915875,"exit_code":0,"original_token_count":387,"output":"<stdin>:4: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:4: RuntimeWarning: overflow encountered in matmul\n<stdin>:4: RuntimeWarning: invalid value encountered in matmul\n<stdin>:6: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:6: RuntimeWarning: overflow encountered in matmul\n<stdin>:6: RuntimeWarning: invalid value encountered in matmul\n<stdin>:9: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:9: RuntimeWarning: overflow encountered in matmul\n<stdin>:9: RuntimeWarning: invalid value encountered in matmul\n0 256 row norms [0.91 1.07 1.87] S [0.87 0.99 1.78] row cos 0.807 energy mean 0.272 0.279\n256 1024 row norms [0.86 1.12 1.28] S [0.76 1.03 1.25] row cos 0.631 energy mean 0.106 0.086\n1024 4096 row norms [0.82 1.07 1.3 ] S [0.75 0.98 1.25] row cos 0.669 energy mean 0.24 0.221\n4096 16384 row norms [0.81 1.06 1.59] S [0.76 0.99 1.5 ] row cos 0.771 energy mean 0.41 0.401\n16384 32768 row norms [0.84 1.11 1.79] S [0.79 1.05 1.7 ] row cos 0.835 energy mean 0.546 0.549\n32768 65536 row norms [0.93 1.21 1.85] S [0.88 1.16 1.76] row cos 0.884 energy mean 0.653 0.661\n65536 98304 row norms [0.99 1.29 1.87] S [0.95 1.25 1.77] row cos 0.912 energy mean 0.725 0.735\n98304 128000 row norms [1.26 1.76 1.86] S [1.24 1.67 1.77] row cos 0.984 energy mean 0.944 0.942\n128000 128256 row norms [1.87 1.87 1.88] S [1.77 1.78 1.79] row cos 0.996 energy mean 0.992 0.988\nsingulars [2.0304516e+05 6.0069692e+03 3.9877835e+02 2.3918910e+02 1.4387701e+02\n 4.9450565e+01 2.5702822e+01 1.0373856e+01 6.8691087e+00]\n"}
```

</details>

**19:01:43.199** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:01:57.305** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:02:09.931** · Activity

- Deriving residual layer maps

<details>
<summary>19:02:13.577 · Call 004 · exec</summary>

```javascript
text(await tools.exec_command({cmd:`python3 - <<'PY'
import numpy as n
z=n.load("inputs/teacher.npz");t=z["token_embedding.weight"];s=n.load("inputs/student_embedding.npy",mmap_mode='r');m=t.T@s;u,d,v=n.linalg.svd(m,full_matrices=False)
for j in (0,1,3,5,7,9,10,11):
 p=f"blocks.{j}."
 def w(k):return z[p+k+".weight"]
 qs,ks,vs=w("attention.qkv_proj").reshape(3,512,512)
 o=w("attention.out_proj")
 g=w("ffn.gate_proj");a=w("ffn.up_proj");d=w("ffn.down_proj")
 print(j,'Q,K,V,O,G,U,D preserved squared norm',n.round([n.square(v@u).sum()/n.square(v).sum() for v in (qs,ks,vs,o.T,g,a,d.T)],2))
 meanread = w("ffn.down_proj") @ ((g*a*w("ffn_norm")**2).sum(1)*.5)
 print('meanwrite subspace retention',round(n.linalg.norm(meanread@u)**2/n.linalg.norm(meanread)**2,3))
PY`,workdir:"run"}))
```

</details>

<details>
<summary>19:02:14.656 · Return 004 · exec · Exit 0</summary>

```text
Script completed
Wall time 1.1 seconds
Output:

{"chunk_id":"[id]","wall_time_seconds":0.908195291,"exit_code":0,"original_token_count":409,"output":"<stdin>:2: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:2: RuntimeWarning: overflow encountered in matmul\n<stdin>:2: RuntimeWarning: invalid value encountered in matmul\n<stdin>:9: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:9: RuntimeWarning: overflow encountered in matmul\n<stdin>:9: RuntimeWarning: invalid value encountered in matmul\n<stdin>:10: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:10: RuntimeWarning: overflow encountered in matmul\n<stdin>:10: RuntimeWarning: invalid value encountered in matmul\n<stdin>:11: RuntimeWarning: divide by zero encountered in matmul\n<stdin>:11: RuntimeWarning: overflow encountered in matmul\n<stdin>:11: RuntimeWarning: invalid value encountered in matmul\n0 Q,K,V,O,G,U,D preserved squared norm [0.73 0.73 0.66 0.58 0.65 0.66 0.63]\nmeanwrite subspace retention 0.593\n1 Q,K,V,O,G,U,D preserved squared norm [0.64 0.65 0.64 0.6  0.63 0.63 0.62]\nmeanwrite subspace retention 0.645\n3 Q,K,V,O,G,U,D preserved squared norm [0.66 0.65 0.64 0.61 0.64 0.64 0.63]\nmeanwrite subspace retention 0.513\n5 Q,K,V,O,G,U,D preserved squared norm [0.64 0.66 0.64 0.62 0.64 0.63 0.63]\nmeanwrite subspace retention 0.56\n7 Q,K,V,O,G,U,D preserved squared norm [0.66 0.64 0.65 0.65 0.65 0.65 0.63]\nmeanwrite subspace retention 0.637\n9 Q,K,V,O,G,U,D preserved squared norm [0.66 0.66 0.65 0.67 0.67 0.67 0.63]\nmeanwrite subspace retention 0.661\n10 Q,K,V,O,G,U,D preserved squared norm [0.66 0.66 0.65 0.69 0.67 0.67 0.63]\nmeanwrite subspace retention 0.659\n11 Q,K,V,O,G,U,D preserved squared norm [0.65 0.66 0.63 0.66 0.69 0.69 0.64]\nmeanwrite subspace retention 0.679\n"}
```

</details>

**19:02:24.323** · Message to [Main session](../Astra_Codex_Transcript.md)

<a id="reply-1"></a>

### 19:02:30.922 · Reply 1

The teacher’s attention and feed-forward write weights grow substantially across depth. Blocks 7, 10, and 11 contain unusually strong attention heads. I reported those heads, feed-forward pruning estimates, and embedding alignment statistics to the parent agent. All measurements used static parameter tensors.
