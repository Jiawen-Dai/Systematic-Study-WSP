"""Independently recompute numerical observations in the four original replies."""
import json
from pathlib import Path

import numpy as np


here = Path(__file__).resolve().parent
root = here.parent.parent
checks = {case: [] for case in ("CNN-VISUAL", "CNN-STATIC", "VIT-VISUAL", "VIT-STATIC")}


def raw(folder):
    packet = json.loads((root / folder / "weights.json").read_text())
    return {k: np.array(v, dtype=np.int64) for k, v in packet["tensors"].items()}, packet["unit_denominator"]


def record(case, row, description, actual, quoted, decimals=0):
    actual = np.asarray(actual)
    quoted = np.asarray(quoted)
    atol = 0 if np.issubdtype(quoted.dtype, np.integer) else 0.5 * 10.0**(-decimals) + 1e-12
    matches = actual.shape == quoted.shape and np.allclose(actual, quoted, rtol=0, atol=atol)
    checks[case].append(dict(row=row, metric=description, quoted=quoted.tolist(),
                             recomputed=actual.tolist(), matches=bool(matches)))


def product(left, *rest):
    """Multiply the small weight matrices in sequence with explicit contractions."""
    for right in rest:
        left = np.einsum("...ij,jk->...ik", left, right, optimize=False)
    return left


def cos(a, b):
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


def cosines(arr):
    units = arr / np.linalg.norm(arr, axis=1, keepdims=True)
    return product(units, units.T)


def corr(x, y):
    return cos(x - x.mean(), y - y.mean())


c0, cden = raw("CNN/Weight-Only_Computation/01_Initial_Sandbox")
F = c0["fc.weight"]
a, b, c = (c0[f"conv{i}.weight"] for i in (1, 2, 3))
def cv(i, metric, actual, quoted): record("CNN-VISUAL", i, metric, actual, quoted)
cv(0,"fc[0,198:200]",F[0,198:200],[187717,247152])
cv(0,"conv3[49,13,1,:]",c[49,13,1],[-1090896,342857,351100])
cv(0,"fc[3,198:200]",F[3,198:200],[-94508,41153])
cv(1,"fc[1,80:84]",F[1,80:84],[-96288,-78404,432282,828787])
cv(1,"fc[1,204:208]",F[1,204:208],[100918,295312,493162,492157])
cv(2,"fc[2,40:44]",F[2,40:44],[457135,511047,287340,312395])
cv(2,"conv3[10,0,0,1], conv3[10,6,1,1]",[c[10,0,0,1],c[10,6,1,1]],[233103,-299242])
cv(2,"conv2[0,0,1,1], conv2[6,0,1,1]",[b[0,0,1,1],b[6,0,1,1]],[451075,-886001])
cv(3,"fc[3,48:52]",F[3,48:52],[170547,287449,267620,199821])
cv(3,"number of negative conv3[12,27] entries; center value",[(c[12,27]<0).sum(),c[12,27,1,1]],[9,-599537])
cv(3,"conv2[27,12] center and conv1[12] red and blue centers",[b[27,12,1,1],a[12,0,1,1],a[12,2,1,1]],[219697,-245943,323820])
cv(4,"fc[4,176:180]",F[4,176:180],[225220,369748,560777,690394])
cv(4,"fc[7,176:180]",F[7,176:180],[44134,33096,466852,353421])
cv(4,"conv3[44,7,2,:]",c[44,7,2],[-907119,-451158,-489439])
cv(5,"fc[5,192:196]",F[5,192:196],[444176,1009,-222766,-115655])
cv(5,"fc[6,192:196]",F[6,192:196],[398788,-13165,-36852,-56927])
cv(6,"fc[6,192]; conv3[48,13] upper right and lower left",[F[6,192],c[48,13,0,2],c[48,13,2,0]],[398788,659783,-353782])
cv(6,"minimum and maximum of fc[6,48:52]",[F[6,48:52].min(),F[6,48:52].max()],[-381258,-276507])
cv(7,"fc[7,36:40]",F[7,36:40],[-243723,-135161,473573,409681])
cv(7,"fc[7,176:180]",F[7,176:180],[44134,33096,466852,353421])
cv(8,"fc[8,156:160]",F[8,156:160],[286269,244638,66763,414201])
cv(8,"fc[9,156:160]",F[9,156:160],[177160,455974,221605,192718])
cv(8,"negative entries among fc[8:10,240:244]",(F[8:10,240:244]<0).sum(),8)
cv(9,"fc[9,40:44]",F[9,40:44],[175073,202387,173248,222493])
cv(9,"fc[8,40:44]",F[8,40:44],[124195,-182879,-50810,-205749])

F = F / cden
S1,S2,S3 = (w.sum(axis=(-2,-1)) / cden for w in (a,b,c))
upper,lower = F.reshape(10,64,2,2).mean(axis=-1).transpose(2,0,1)
mid = np.array([product(half, S3, S2) for half in (upper,lower)])
rgb = product(mid, S1)
br = rgb[:,:,2] - rgb[:,:,0]
gr = rgb[:,:,1] - rgb[:,:,0]
Wcos = cosines(F)
np.fill_diagonal(Wcos, -np.inf)
def cs(i, m, x, y, dp=2): record("CNN-STATIC",i,m,x,y,dp)
cs(0,"upper B-R, lower G-R",[br[0,0],gr[1,0]],[12.32,41.19])
cs(0,"lower-half cosine 0,3",cos(lower[0],lower[3]),0.462,3)
cs(1,"B-R upper and lower",br[:,1],[64.52,124.81])
cs(1,"index with greatest lower B-R",br[1].argmax(),1)
cs(2,"upper/lower B-R and lower channel 15",[br[0,2],br[1,2],mid[1,2,15]],[-49.02,-60.53,72.19])
cs(2,"count of positive center-column and negative right-column coefficients in conv1[15]",[(a[15,:,:,1]>0).sum(),(a[15,:,:,2]<0).sum()],[9,9])
cs(3,"upper RGB",rgb[0,3],[7.97,13.69,-27.36])
cs(3,"channel 15 upper/lower rows 3 and 0",mid[:,[3,0],15].T,[[37.03,61.01],[-10.73,23.51]])
cs(4,"lower-half cosine 4,7",cos(lower[4],lower[7]),0.402,3)
cs(4,"channel 15 upper/lower rows 4 and 7",mid[:,[4,7],15].T,[[-10.84,-16.73],[61.59,81.30]])
cs(5,"readout cosine 5,6",Wcos[5,6],0.278,3)
cs(5,"readout cosine 5,6 is highest",int(np.isclose(Wcos[5,6],Wcos.max())),1)
cs(5,"lower G-R rows 5 and 6",gr[1,[5,6]],[-19.48,10.86])
cs(6,"upper/lower G-R",gr[:,6],[5.23,10.86])
cs(6,"readout cosine with row 0, for rows 6 and 5",Wcos[[6,5],0],[0.05,-0.18])
cs(7,"upper/lower B-R and lower coefficient 15",[br[0,7],br[1,7],mid[1,7,15]],[66.50,-30.95,81.30])
cs(7,"row with highest lower coefficient 15",mid[1,:,15].argmax(),7)
cs(8,"upper/lower B-R",br[:,8],[54.60,46.06])
cs(8,"upper/lower coefficient 15",mid[:,8,15],[-58.25,-47.21])
cs(9,"upper coefficient 15 rows 9,8",mid[0,[9,8],15],[-54.20,-58.25])
cs(9,"lower G-R and G-B",[gr[1,9],rgb[1,9,1]-rgb[1,9,2]],[30.34,43.14])

v0, vden = raw("ViT/Weight-Only_Computation/01_Initial_Sandbox")
H, P = v0["head.weight"], v0["patch.weight"]
def vv(i, m, x, y): record("VIT-VISUAL",i,m,x,y)
vv(0,"head rows 0 and 9 at 12,13,25",H[[0,9]][:,[12,13,25]],[[453171,494386,407151],[439218,467662,577866]])
vv(0,"head rows 0 and 9 at 27",H[[0,9],27],[-833081,429207])
vv(1,"head[1,4], head[1,23]",H[1,[4,23]],[372027,282360])
vv(1,"patch[4,green and blue,2,2]",P[4,1:,2,2],[-178572,109548])
vv(1,"patch[23,:,0,2]",P[23,:,0,2],[85761,129978,237622])
vv(2,"head[2,21]; max index in column 21",[H[2,21],H[:,21].argmax()],[528210,2])
vv(2,"patch[21,:,1,3]",P[21,:,1,3],[-54563,257576,-84572])
vv(3,"head[3,8]; head[3,23]; smallest/largest indices",[H[3,8],H[3,23],H[:,8].argmin(),H[:,23].argmax()],[-771218,569063,3,3])
vv(3,"head[6,8], head[1,23]",[H[6,8],H[1,23]],[-400132,282360])
vv(4,"head[4,8], head[4,23]",H[4,[8,23]],[540007,-497251])
vv(4,"patch[8,:,2,1] and patch[23,:,3,2]",[P[8,:,2,1],P[23,:,3,2]],[[-106856,233780,-54331],[-61112,76387,164560]])
vv(5,"head rows 5 and 7 at 5,14,15,24,27",H[[5,7]][:,[5,14,15,24,27]],[[540972,280471,-192971,-351025,-324612],[309882,290551,-420206,-276470,-284879]])
vv(6,"head[6,6]; head[6,14]; largest/smallest indices",[H[6,6],H[6,14],H[:,6].argmax(),H[:,14].argmin()],[744110,-567622,6,6])
vv(6,"patch[6,green and blue,3,2]",P[6,1:,3,2],[-22273,166778])
vv(6,"patch[14,:,0,2]",P[14,:,0,2],[-176424,169368,121128])
vv(7,"head[7,14], head[5,14], head[7,19], head[5,19]",[H[7,14],H[5,14],H[7,19],H[5,19]],[290551,280471,475231,166778])
vv(9,"head rows 9 and 0 at 12,13 and 16",H[[9,0]][:,[12,13,16]],[[439218,467662,-412680],[453171,494386,498025]])

w = {k:a/vden for k,a in v0.items()}
P,H = w["patch.weight"], w["head.weight"]
F0,G0 = w["blocks.0.fc1.weight"], w["blocks.0.fc2.weight"]
def B(i):
    block = "blocks.%d." % i
    GF = product(w[block+"fc2.weight"], w[block+"fc1.weight"])
    OV = product(w[block+"proj.weight"], w[block+"qkv.weight"][64:96])
    return product(np.eye(32) + 0.5 * GF, np.eye(32) + OV)
U = product(H, B(2), B(1), G0)
path_cos = cosines(U)
head_cos = cosines(H)
np.fill_diagonal(head_cos,-np.inf)
norms = np.linalg.norm(H,axis=1)
K_rgb = (product(F0, P.reshape(32,48))).reshape(56,3,4,4)
K = K_rgb.sum(axis=1)
row_sd = K.mean(axis=2).std(axis=1)
col_sd = K.mean(axis=1).std(axis=1)
inner = K - K.mean(axis=1,keepdims=True) - K.mean(axis=2,keepdims=True) + K.mean(axis=(1,2),keepdims=True)
texture = np.linalg.norm(K-K.mean(axis=(1,2),keepdims=True),axis=(1,2))
mix = np.linalg.norm(inner,axis=(1,2))
row_corr, col_corr, mix_corr, texture_corr = (np.array([corr(u,desc) for u in U]) for desc in (row_sd,col_sd,mix,texture))
C = product(H, P.sum(axis=(2,3)))
green = C[:,1] - (C[:,0]+C[:,2])/2
g = K_rgb[:,1].sum(axis=(1,2)) - K_rgb[:,[0,2]].sum(axis=(1,2,3))/2
HG = product(H, G0)
def vs(i, m, x, y): record("VIT-STATIC",i,m,x,y,3)
vs(0,"head cosine 0,1",head_cos[0,1],0.344)
vs(0,"head cosine 0,1 is maximal",int(np.isclose(head_cos[0,1],head_cos.max())),1)
vs(0,"row/column kernel correlations",[row_corr[0],col_corr[0]],[0.416,-0.452])
vs(1,"row/column kernel correlations",[row_corr[1],col_corr[1]],[0.388,0.169])
vs(1,"head cosine 1,0",head_cos[1,0],0.344)
vs(2,"RGB coefficient sums",C[2],[-0.296,1.113,-0.374])
vs(2,"row/column kernel correlations",[row_corr[2],col_corr[2]],[-0.325,0.006])
vs(3,"two-way texture correlations rows 3 and 2",mix_corr[[3,2]],[0.580,-0.170])
vs(3,"strongest two-way texture row",mix_corr.argmax(),3)
vs(4,"U cosine 4,8",path_cos[4,8],0.636)
vs(4,"column correlations rows 4 and 8",col_corr[[4,8]],[0.373,0.378])
vs(4,"position/brightness correlations rows 4,8",[corr(HG[i],F0[:,3]*K.sum(axis=(1,2))) for i in [4,8]],[0.260,0.122])
vs(5,"head norm row 5",norms[5],1.471)
vs(5,"two lowest head norms",np.argsort(norms)[:2],[7,5])
vs(5,"U cosine 5,7",path_cos[5,7],0.389)
vs(5,"green contrast rows 5,7",green[[5,7]],[2.459,0.663])
vs(6,"RGB coefficient sums",C[6],[1.047,-2.828,2.689])
vs(6,"highest blue coefficient row",C[:,2].argmax(),6)
vs(6,"row-mean correlations rows 6 and 9",row_corr[[6,9]],[0.356,0.026])
vs(7,"head norm row 7",norms[7],1.386)
vs(7,"nearest other head row by cosine",head_cos[7].argmax(),5)
vs(7,"raw head and U cosines to row 5",[head_cos[7,5],path_cos[7,5]],[0.055,0.389])
vs(8,"position/green contrast correlations rows 8,4",[corr(HG[i],F0[:,3]*g) for i in [8,4]],[0.229,-0.012])
vs(8,"U cosine 8,4",path_cos[8,4],0.636)
vs(9,"within-patch texture correlations rows 9 and 6",texture_corr[[9,6]],[-0.344,0.061])
vs(9,"lowest texture correlation row",texture_corr.argmin(),9)
vs(9,"blue coefficient row 9",C[9,2],0.838)

# The two discrepancies are part of the original submission and its audit.
archived = json.loads((here / "permission-results.json").read_text())
for run in archived["runs"]:
    case = run["case_id"]
    expected = run["numerical_evidence_checks"]
    assert len(expected) == len(checks[case])
    for ref, item in zip(expected, checks[case]):
        for key in ("metric", "row", "quoted", "matches"):
            assert ref[key] == item[key], (case, key)
        np.testing.assert_allclose(item["recomputed"], ref["recomputed"], rtol=1e-9, atol=1e-10)
for case, claims in checks.items():
    bad = [q for q in claims if not q["matches"]]
    print(case,len(claims),"groups of numerical claims checked,",len(bad),"discrepancies")
    for q in bad:
        print(q)

# Appendix F.1. Keep the four sensitivity checks distinct from the submitted calculation.
print("CNN blue minus red, top and bottom", br[:, [1, 8]].T.round(2).tolist())
print("ViT head cosine", round(float(head_cos[0, 1]), 3))
print("ViT green contrasts", green[[5, 7]].round(3).tolist())
print("ViT horizontal correlations", row_corr[:2].round(3).tolist())
for kind in ("H", "mlp", "mlp+ov", "sub", "mlpc"):
    u = H.copy()
    for i in [2, 1]:
        block = f"blocks.{i}."
        if kind != "H":
            scale = 0.5 if kind == "sub" else 1
            u = u + product(scale * u, w[block+"fc2.weight"], w[block+"fc1.weight"])
        if kind in ("mlp+ov", "sub"):
            u = u + product(u, w[block+"proj.weight"], w[block+"qkv.weight"][64:])
    u = product(u, G0)
    if kind == "mlpc":
        u -= u.mean(axis=0, keepdims=True)
    vertical = np.array([corr(x, col_sd) for x in u[:2]])
    assert vertical[1] > vertical[0]
    if kind == "sub":
        np.testing.assert_allclose(vertical, col_corr[:2])
    print(kind, "vertical correlations", vertical.round(3).tolist())
