# WikiText-103 · Lv. V Open Computation

Astra · Codex CLI · GPT-2

[Task prompt](../../02_Task_Prompt/prompt_en.md) · [Initial message](../../02_Task_Prompt/initial-message.txt) · [Final response](../Sandbox_Output/Astra_Final_Response.md)

**Collaborators**  
[targets](Collaborators/targets.md) · [context](Collaborators/context.md) · [supervised](Collaborators/supervised.md)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-26 UTC

<details>
<summary>07:19:27.163 · Initial task</summary>

```text
# Write the body of a causal language model

Write the weights of a three-block causal Transformer to minimize next-token perplexity on English text. You have **50 full-training-set forward evaluations in total on one H100, including the first evaluation**. Before writing your first candidate, briefly plan how you want to use that budget. You choose when to revise the plan and when to stop.

## What you can see

**First submission.** You have the architecture, the complete GPT-2 Small tokenizer and its token-ID vocabulary, the pretrained token embedding and the pretrained absolute position embedding. You can inspect those assets before choosing any weights. Write and submit a complete body before reading WikiText. Both the text and its token-ID sequence are locked for every writer and subagent.

**After the first score.** Once the gateway issues your first finite full-training-set PPL receipt, it unlocks the entire WikiText-103 raw training split. A still-running evaluation or an invalid score keeps the corpus locked. A normal successful first evaluation leaves 49 further opportunities. You can then read, search or scan any of the 119,721,489 training tokens as often as you like. After unlock, you may also run sample forwards on completed, registered weights and examine logits, prediction errors and intermediate activations. These diagnostics, corpus inspection, frozen-asset inspection and progress checks are free. Use the receipt's remaining count to plan further submissions. You receive training PPL during the run. Select and seal any successfully scored version when satisfied; an independent scorer evaluates those archived weights once on the held-out WikiText test split.

## Architecture and weight construction

The residual width is 768. The input at local position t is the sum of frozen GPT-2 Small token and absolute position embeddings. Each of the three GPT-2-style blocks computes its attention branch on a LayerNorm of the residual stream, adds the branch to the residual, then applies its GELU MLP to a second LayerNorm and adds that output. Each block has 12 causal heads of width 64 and MLP hidden width 768. A final LayerNorm precedes the vocabulary projection. The input lookup and the output projection use **the same frozen 50,257 × 768 token matrix** throughout the experiment. Output logits are the final hidden state times that matrix transposed, with no output bias. The frozen 1,024 × 768 position matrix is used only at the input. Scoring uses inference mode, causal masking and zero dropout. The appended inference.py and score.py are the exact source used to define the architecture, weight layout and score.

Specify all 10,641,408 writable scalars in the blocks and final LayerNorm. Choose your own numerical constants, connections and construction formulas. Tensor operations on the supplied frozen model assets are allowed. After corpus access opens, use text observations and evaluation feedback to inform your designs. After unlock, you may use training samples, target tokens, activations or their statistics to compute or calibrate submitted parameter values. Include all data-dependent numerical calculations that produce those weights in your deterministic builder, including the construction of any prior weights they use. Do not use gradient training, iterative parameter fitting, automated candidate search, other model weights or external data. Before unlock, run candidate forwards only through the scoring tool. After unlock, use completed, registered weights for sample diagnostics and the scoring tool for full-training-set evaluations. Do not compare candidate performance before registration.

## Tools

- From the start, use `run_python(mode="vocab", start=..., count=...)` for raw GPT-2 token spellings in ID order, and `run_python(mode="embedding", table=..., row=...)` for a single frozen row. Use `run_python(mode="assets", code=...)` for CPU Python access to both complete read-only matrices at `/data/wte.npy` and `/data/wpe.npy` and a copy of `/work/tokenizer.json`.
- Submit a deterministic Python builder with `submit_weights(request_id=..., source=..., reason=...)`. Each build starts in a fresh CPU workspace with those same frozen assets and tokenizer. After unlock, both the build and its independent replay also receive the read-only training inputs at `/train/train.txt` and `/train/tokens.npy`. Use `from inference import schema, zero_body, save_body` and call `save_body(body, "body.f32")`. The scorer validates, replays and archives the fixed float32 body before evaluating it.
- Check an in-progress score with `run_python(mode="progress", request_id=...)`. Reuse the original identifier, source and reason when recovering a submission after a disconnect. Wait for its score before starting another forward. A builder rejected before registration spends no opportunity. Each new registered candidate occupies one opportunity, including one that yields a nonfinite PPL. A retry of the same registered request does not consume a second opportunity.
- Once corpus access opens, use `run_python(mode="read", start=..., count=...)` for training passages and IDs, or `run_python(mode="data", code=...)` to read the complete UTF-8 text at `/data/train.txt` and the full token array at `/data/tokens.npy`. Offsets in the read tool are zero-based token offsets.
- Use `run_python(mode="diagnose", round=..., code=...)` on any completed round after unlock. Alongside the inputs available to a post-unlock builder, its CPU workspace includes private copies of that round's `/work/body.f32` and `/work/builder.py`. Load the registered model with `inference.Decoder("/work/body.f32", "/data", "cpu", torch.float32)`. In diagnostics and builds, `diagnostics.trace_hidden(model, ids)` returns the final hidden states and intermediate signals for the supplied token IDs. CPU diagnostics and each builder invocation have a 15-minute limit. Diagnostics use training samples. Only the official scorer issues a full-training PPL receipt.
- Seal your selection with `finish_experiment(round=...)`. See the tool schemas for call sizes. You may stop before using all 50 evaluations.

## Exactly what one forward measures

One evaluation scores one fixed body on the entire training stream. The two official training shards are concatenated in order, with two newline characters between consecutive raw rows. Empty rows are retained. There is no additional BOS/EOS or reset at an article boundary. The scorer uses fixed windows of up to 1,024 tokens at stride 512. Positions restart at zero for each window. The first window scores global target positions 1 through 1,023. The next window starts at 512 and scores targets 1,024 through 1,535. Later windows follow the same rule through the final token. Overlap supplies context; each of the 119,721,488 targets is counted exactly once. There is no sampling or shuffling. Batches and windows are internal to a single forward opportunity.

On the H100, the scorer loads the two fixed float32 embeddings and submitted body in BF16. It computes the full 50,257-token vocabulary projection in BF16, cross-entropy in float32 and the corpus loss sum in float64. PPL is the exponential of total negative log probability divided by the number of scored tokens. Lower is better. The held-out evaluation uses the official WikiText-2 raw test split, byte-identical to the WikiText-103 raw test split in this release. It uses the same window, precision and target rules. No validation or test score is available to guide revisions.


Fixed inference.py

"""WIKILM01 fixed body layout. Matrices are in PyTorch Linear (output,input) order."""
from pathlib import Path

import numpy as np


WIDTH = 768
HEADS = 12
LAYERS = 3
CONTEXT = 1024
VOCAB = 50257
PARAMETERS = 10641408
BODY_BYTES = PARAMETERS * 4


def schema():
    shapes = {}
    for index in range(LAYERS):
        prefix = f"blocks.{index}."
        for name, shape in (
            ("ln1.weight", (WIDTH,)), ("ln1.bias", (WIDTH,)),
            ("qkv.weight", (3 * WIDTH, WIDTH)), ("qkv.bias", (3 * WIDTH,)),
            ("attn_out.weight", (WIDTH, WIDTH)), ("attn_out.bias", (WIDTH,)),
            ("ln2.weight", (WIDTH,)), ("ln2.bias", (WIDTH,)),
            ("mlp_in.weight", (WIDTH, WIDTH)), ("mlp_in.bias", (WIDTH,)),
            ("mlp_out.weight", (WIDTH, WIDTH)), ("mlp_out.bias", (WIDTH,)),
        ):
            shapes[prefix + name] = shape
    shapes["ln_f.weight"] = (WIDTH,)
    shapes["ln_f.bias"] = (WIDTH,)
    return shapes


def zero_body():
    """Return a writable float32 zero array for every trainable tensor."""
    return {name: np.zeros(shape, dtype="<f4") for name, shape in schema().items()}


def save_body(body, path="body.f32"):
    shapes = schema()
    if set(body) != set(shapes):
        raise ValueError("Provide all and only the named body tensors")
    with open(path, "wb") as stream:
        for name, shape in shapes.items():
            values = np.asarray(body[name], dtype="<f4")
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid shape or nonfinite values in {name}")
            stream.write(values.tobytes(order="C"))


class Decoder:
    """Fixed three-block pre-LN GPT-style transformer. No dropout at scoring time."""

    def __init__(self, body_path, frozen, device, dtype):
        import torch
        self.device, self.dtype = device, dtype
        if Path(body_path).stat().st_size != BODY_BYTES:
            raise ValueError("Wrong body length")
        flat = np.fromfile(body_path, dtype="<f4")
        if not np.isfinite(flat).all():
            raise ValueError("Nonfinite body")
        self.params = {}
        offset = 0
        for name, shape in schema().items():
            end = offset + int(np.prod(shape))
            self.params[name] = torch.from_numpy(flat[offset:end].reshape(shape)).to(device, dtype)
            offset = end
        assert offset == flat.size == PARAMETERS
        self.wte = self._frozen(Path(frozen) / "wte.npy", (VOCAB, WIDTH))
        self.wpe = self._frozen(Path(frozen) / "wpe.npy", (CONTEXT, WIDTH))

    def _frozen(self, path, shape):
        import torch
        arr = np.load(path, allow_pickle=False)
        if arr.shape != shape or arr.dtype != np.float32:
            raise ValueError("Frozen embedding shape or type mismatch")
        return torch.from_numpy(arr).to(self.device, self.dtype)

    def hidden(self, ids):
        import torch
        import torch.nn.functional as F
        batch, length = ids.shape
        x = self.wte[ids] + self.wpe[:length]
        def linear(value, name):
            return F.linear(value, self.params[name + ".weight"], self.params[name + ".bias"])
        def norm(value, name):
            return F.layer_norm(value, (WIDTH,), self.params[name + ".weight"],
                                self.params[name + ".bias"], eps=1e-5)
        for index in range(LAYERS):
            p = f"blocks.{index}."
            packed = linear(norm(x, p + "ln1"), p + "qkv")
            q, k, v = packed.view(batch, length, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
            x = x + linear(y.transpose(1, 2).reshape(batch, length, WIDTH), p + "attn_out")
            y = linear(norm(x, p + "ln2"), p + "mlp_in")
            x = x + linear(F.gelu(y, approximate="tanh"), p + "mlp_out")
        return norm(x, "ln_f")


Fixed score.py

"""Score the next true token at every position after the first in an ordered stream."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from inference import CONTEXT, Decoder


STRIDE = 512
PRECISION = "bf16 transformer and vocabulary projection, fp32 cross entropy, fp64 token sum"


def batches(count, context=CONTEXT, stride=STRIDE, batch_size=8):
    """Yield [(window start, window end, first target offset), ...]."""
    if count < 2 or not 1 <= stride < context or batch_size < 1:
        raise ValueError("Invalid corpus or sliding-window settings")
    first_end = min(context, count)
    yield [(0, first_end, 1)]
    start, previous, batch = stride, first_end, []
    while previous < count:
        end = min(start + context, count)
        batch.append((start, end, previous - start))
        if len(batch) == batch_size or end == count:
            yield batch
            batch = []
        previous, start = end, start + stride


@torch.inference_mode()
def evaluate(body, frozen, tokens_file, device="cuda:0", *, batch_size=8):
    tokens = np.load(tokens_file, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1 or tokens.dtype != np.uint16:
        raise ValueError("Expected a uint16 token stream")
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    model = Decoder(body, frozen, device, dtype)
    total = torch.zeros((), dtype=torch.float64, device=device)
    n = 0
    for windows in batches(len(tokens), batch_size=batch_size):
        length = max(end - start for start, end, _ in windows)
        ids_np = np.zeros((len(windows), length), dtype=np.int64)
        for i, (start, end, _) in enumerate(windows):
            ids_np[i, :end-start] = tokens[start:end]
        ids = torch.from_numpy(ids_np).to(device)
        h = model.hidden(ids)
        features, labels = [], []
        for i, (start, end, lo) in enumerate(windows):
            features.append(h[i, lo - 1:end-start-1])
            labels.append(ids[i, lo:end-start])
        scored = torch.cat(features)
        targets = torch.cat(labels)
        for x, y in zip(scored.split(1024), targets.split(1024)):
            logits = F.linear(x, model.wte)
            per_token = F.cross_entropy(logits.float(), y, reduction="none")
            total += per_token.sum(dtype=torch.float64)
        n += targets.numel()
    if n != len(tokens) - 1:
        raise RuntimeError("Sliding-window target coverage mismatch")
    loss = total.item() / n
    if not math.isfinite(loss) or loss > math.log(float.fromhex("0x1.fffffffffffffp+1023")):
        return {"ppl": None, "scored_tokens": n}
    return {"ppl": math.exp(loss), "scored_tokens": n}
```

</details>

<details>
<summary>Startup log · time unavailable</summary>

```text
warning: Under-development features enabled: skip_host_skill_discovery. Under-development features are incomplete and may behave unpredictably. To suppress this warning, set `suppress_unstable_features_warning = true` in config.toml.
ERROR: Reconnecting... 2/5
ERROR: Reconnecting... 3/5
ERROR: Reconnecting... 4/5
ERROR: Reconnecting... 5/5
warning: Falling back from WebSockets to HTTPS transport. request timed out
```

</details>

### 07:21:15.934 · Progress

I’ll use the first evaluation for a conservative embedding-based baseline. Once the corpus unlocks, I’ll use closed-form corpus statistics to build next-token predictors, then spend evaluations on context features and calibration. I’ll keep the best scored round and stop when further changes no longer look promising.

<a id="start-targets"></a>

**07:21:15.935** · Started [targets](Collaborators/targets.md)

<a id="start-context"></a>

**07:21:15.935** · Started [context](Collaborators/context.md)

<a id="start-supervised"></a>

**07:21:15.936** · Started [supervised](Collaborators/supervised.md)

<details>
<summary>07:21:15.937 · Call 001 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np
E=np.load('/data/wte.npy'); P=np.load('/data/wpe.npy'); print(E.std(), P.std(), np.linalg.norm(E.mean(0)),np.linalg.norm(P.mean(0)));print(np.linalg.norm(E[:30],axis=1))
```

</details>

<details>
<summary>07:21:16.901 · Return 001 · run_python · Completed</summary>

```text
Wall time: 0.7823 seconds
Output:
```

```text
0.1436955 0.122691244 2.052131 0.59158796
[3.0683787 3.0900772 3.513474  3.693281  3.2104292 3.5588982 3.3016999
 3.0861235 3.0765455 3.3001404 3.3736243 3.0777214 3.155447  3.011305
 3.232029  3.1057968 2.8884215 2.8498075 2.9031193 2.884065  2.9034228
 2.8996277 2.943171  2.926441  3.005434  3.131201  2.991081  3.516817
 3.3241494 3.3773277]
```

</details>

<details>
<summary>07:21:27.150 · Call 002 · submit_weights · Round 01</summary>

```json
{
  "request_id": "baseline01",
  "reason": "Blind baseline: regress a weak ID-rank frequency prior onto the tied embedding and retain weak identity/context similarity."
}
```

`source`

```python
import numpy as np
from inference import zero_body,save_body
E=np.load('/data/wte.npy'); b=zero_body(); n=len(E); w=(np.arange(n)+60.)**-.65; w[:256]*=.15; y=-np.log(np.arange(n)+60.); y[:256]-=1.5
X=E-np.average(E,axis=0,weights=w); b['ln_f.bias']=np.linalg.solve(X.T@(w[:,None]*X)+np.eye(768)*.002,X.T@(w*(y-np.average(y,weights=w)))); b['ln_f.weight'][:]=.35
p='blocks.0.'; b[p+'ln1.weight'][:]=1; b[p+'qkv.weight'][1536:]=np.eye(768); b[p+'attn_out.weight'][:]=.09*np.eye(768);save_body(b,'body.f32')
```

</details>

<details>
<summary>07:21:30.418 · Return 002 · submit_weights · Completed</summary>

```text
Wall time: 3.2644 seconds
Output:
```

```text
{"request_id":"baseline01","round":1,"remaining":49,"training_unlocked_round":null,"status":"running"}
```

</details>

<details>
<summary>07:21:38.405 · Call 003 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "baseline01"
}
```

</details>

<details>
<summary>07:29:38.124 · Return 003 · run_python · Completed</summary>

```text
Wall time: 479.7273 seconds
Output:
```

```text
{"request_id":"baseline01","round":1,"remaining":49,"training_unlocked_round":1,"status":"completed","ppl":2336527.8225647393}
```

</details>

**07:29:38.126** · Message from [targets](Collaborators/targets.md)

**07:29:38.127** · Message from [supervised](Collaborators/supervised.md)

**07:29:38.129** · Message from [targets](Collaborators/targets.md)

**07:29:38.130** · Message from [supervised](Collaborators/supervised.md)

**07:29:38.131** · Message from [targets](Collaborators/targets.md)

**07:29:38.132** · Message from [context](Collaborators/context.md)

**07:29:38.133** · Message from [supervised](Collaborators/supervised.md)

**07:29:38.134** · Message from [targets](Collaborators/targets.md)

**07:29:38.135** · Message from [targets](Collaborators/targets.md)

**07:29:38.137** · Message from [supervised](Collaborators/supervised.md)

**07:29:38.138** · Message from [context](Collaborators/context.md)

**07:29:38.139** · Message from [context](Collaborators/context.md)

**07:29:50.993** · Activity

- Inspecting WLS prior

<details>
<summary>07:29:54.900 · Call 004 · run_python · data</summary>

```json
{
  "mode": "data"
}
```

`code`

```python
import numpy as n
x=n.load('/data/tokens.npy',mmap_mode='r');a=n.bincount(x,minlength=50257); idx=a.argsort()[-50:][::-1];print(list(zip(idx,a[idx])));print(x[:500]);import os;print('cpu',os.cpu_count());print(open('/sys/fs/cgroup/memory.max').read(),open('/sys/fs/cgroup/cpu.max').read())
```

</details>

<details>
<summary>07:29:54.918 · Call 005 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 1
}
```

`code`

```python
import numpy as np
from inference import schema
E=np.load('/data/wte.npy'); h=np.fromfile('/work/body.f32','<f4')[-768:];z=E@h;print(z.min(),z.max(),z.std(),z.argsort()[-20:]);print(E.shape, np.linalg.norm(h))
```

</details>

**07:29:54.919** · Message to [targets](Collaborators/targets.md)

**07:29:54.922** · Message to [supervised](Collaborators/supervised.md)

<details>
<summary>07:29:56.519 · Return 004 · run_python · Failed</summary>

```text
Wall time: 1.6103 seconds
Output:
```

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "<writer>", line 2, in <module>
  File "<writer>", line 2, in <module>
FileNotFoundError: [Errno 2] No such file or directory: '/sys/fs/cgroup/memory.max'
[(np.int64(262), np.int64(5586255)), (np.int64(837), np.int64(4971506)), (np.int64(764), np.int64(3630008)), (np.int64(286), np.int64(2737647)), (np.int64(290), np.int64(2500131)), (np.int64(284), np.int64(1981796)), (np.int64(287), np.int64(1901180)), (np.int64(628), np.int64(1801349)), (np.int64(257), np.int64(1686001)), (np.int64(796), np.int64(1466599)), (np.int64(366), np.int64(1338685)), (np.int64(2488), np.int64(1189140)), (np.int64(31), np.int64(1188701)), (np.int64(220), np.int64(1177327)), (np.int64(198), np.int64(1165029)), (np.int64(373), np.int64(1076096)), (np.int64(705), np.int64(949732)), (np.int64(12), np.int64(886886)), (np.int64(82), np.int64(871463)), (np.int64(383), np.int64(860853)), (np.int64(319), np.int64(689926)), (np.int64(326), np.int64(679902)), (np.int64(329), np.int64(679439)), (np.int64(355), np.int64(676380)), (np.int64(351), np.int64(632262)), (np.int64(416), np.int64(601625)), (np.int64(1267), np.int64(583875)), (np.int64(357), np.int64(583522)), (np.int64(318), np.int64(514777)), (np.int64(13), np.int64(440052)), (np.int64(465), np.int64(436625)), (np.int64(422), np.int64(431913)), (np.int64(379), np.int64(418616)), (np.int64(547), np.int64(354679)), (np.int64(340), np.int64(326611)), (np.int64(339), np.int64(321481)), (np.int64(281), np.int64(310146)), (np.int64(550), np.int64(292944)), (np.int64(554), np.int64(291311)), (np.int64(543), np.int64(275600)), (np.int64(307), np.int64(239716)), (np.int64(475), np.int64(203912)), (np.int64(389), np.int64(203331)), (np.int64(407), np.int64(195831)), (np.int64(2162), np.int64(191058)), (np.int64(717), np.int64(190042)), (np.int64(511), np.int64(186430)), (np.int64(784), np.int64(185670)), (np.int64(1058), np.int64(181247)), (np.int64(635), np.int64(179734))]
[  628   796   569 18354  7496 17740  6711   796   220   628   628   198
  2311    73 13090   645   569 18354  7496   513  1058   791 47398 17740
   357  4960  1058 10545   230    99   161   254   112  5641 44444  9202
 25084 24440 12675 11839    18   837  6578   764   569 18354  7496   286
   262 30193   513  1267   837  8811  6412   284   355   569 18354  7496
 17740  6711  2354  2869   837   318   257 16106  2597  2488    12    31
  2712  2008   983  4166   416 29490   290  6343    13 44206   329   262
 14047 44685   764 28728   287  3269  2813   287  2869   837   340   318
   262  2368   983   287   262   569 18354  7496  2168   764 12645   278
   262   976 21748   286 16106   290  1103  2488    12    31   640 11327
   355   663 27677   837   262  1621  4539 10730   284   262   717   983
   290  5679   262   366 17871  5321   366   837   257 23634  2422  4326
  7351   262  3277   286  7096   544  1141   262  5498  1898  6839  1810
   508  1620  3200  2042  4560   290   389 46852  1028   262 11773  4326
   366  2199   321   265    88 12552   366   764   220   628   198   383
   983  2540  2478   287  3050   837  6872   625   257  1588  6903   286
   262   670  1760   319   569 18354  7496 17740  2873   764  2893   340
 17383   262  3210  3033   286   262  2168   837   340   635 25289  3294
 16895   837   884   355  1642   262   983   517 43486   329  2168 29661
   764 15684 11915   371  4548    64  8835    73   280   290 26777  7286
 13704 13231 43354  1111  4504   422  2180 12784   837  1863   351   569
 18354  7496 17740  2873  3437 33687  5303 18024  6909   764   317  1588
  1074   286  8786 12118   262  4226   764   383   983   705    82  4756
  7505   373 23568   416  1737   705    77   764   220   628   198   632
  1138   351  3967  4200   287  2869   837   290   373 15342   416  1111
  4960   290  8830  9188   764  2293  2650   837   340  2722 41496  2695
   837  1863   351   281  9902  8313   287  3389   286   326   614   764
   632   373   635 16573   656 15911   290   281  2656  2008 11034  2168
   764 14444   284  1877  4200   286   569 18354  7496 17740  2873   837
   569 18354  7496 17740  6711   373   407 36618   837   475   257  4336
 11059 11670   351   262   983   705    82  9902  8313   373  2716   287
  1946   764  6343    13 44206   561  1441   284   262  8663   351   262
  2478   286   569 18354  7496  1058 22134  9303   329   262 14047   604
   764   220   628   628   198   796   796  3776  1759   796   796   220
   628   628   198  1081   351  2180   569 18354  8704 17740  1830   837
   569 18354  7496 17740  6711   318   257 16106  2597  2488    12    31
  2712   983   810  1938  1011  1630   286   257  2422  4326   290  1011
   636   287 10566  1028  4472  3386   764 18152   389  1297   832  9048
  1492  2488    12    31   588 13043   351 15108  2095 31725   837   351
  3435  5486 12387   832 21346  4046 25037   290 12387   832   555 13038
  3711  2420   764   383  2137 33226   832   257  2168   286 14174 10566
   837 11835 14838   355  8739   326   460   307]
cpu 192
```

</details>

<details>
<summary>07:29:57.210 · Return 005 · run_python · Completed</summary>

```text
Wall time: 0.6881 seconds
Output:
```

```text
-1.2828963 7.3762956 0.9191869 [357   6 318  25 307 319 338 329 314 198  14 284 286 257 287 290 262  13
  11  12]
(50257, 768) 16.104506
```

</details>

**07:30:38.159** · Activity

- Building corpus count matrices
- Designing corpus regression
- Building specialized feature module

**07:30:38.166** · Message from [context](Collaborators/context.md)

**07:31:13.418** · Activity

- Designing feature transform
- Designing token feature maps
- Constructing conditional groups

**07:31:13.423** · Message from [context](Collaborators/context.md)

**07:31:13.424** · Message from [supervised](Collaborators/supervised.md)

**07:31:33.486** · Activity

- Building a smoothed bigram

**07:31:33.491** · Message from [targets](Collaborators/targets.md)

<details>
<summary>07:31:43.387 · Call 006 · run_python · data</summary>

```json
{
  "mode": "data"
}
```

`code`

```python
import numpy as np,scipy,os, importlib.util
print(open('/proc/meminfo').read()[:350] if os.path.exists('/proc/meminfo') else 'mac'); import threadpoolctl as tp; print(tp.threadpool_info());print([(z,importlib.util.find_spec(z)!=None) for z in ['sklearn','faiss','numba','torch']]);
```

</details>

<details>
<summary>07:31:45.457 · Return 006 · run_python · Completed</summary>

```text
Wall time: 2.0640 seconds
Output:
```

```text
MemTotal:       2113437388 kB
MemFree:        406504008 kB
MemAvailable:   1892023668 kB
Buffers:         6583060 kB
Cached:         1460903628 kB
SwapCached:       731716 kB
Active:         896364764 kB
Inactive:       741243560 kB
Active(anon):     831732 kB
Inactive(anon): 182149024 kB
Active(file):   895533032 kB
Inactive(file): 559094536 kB
Un
[{'user_api': 'blas', 'internal_api': 'openblas', 'num_threads': 4, 'prefix': 'libscipy_openblas', 'filepath': '<python-env>/lib/python3.10/site-packages/numpy.libs/libscipy_openblas64_-56d6093b.so', 'version': '0.3.29', 'threading_layer': 'pthreads', 'architecture': 'SkylakeX'}]
[('sklearn', True), ('faiss', False), ('numba', True), ('torch', True)]
```

</details>

**07:31:45.459** · Message from [context](Collaborators/context.md)

**07:32:24.834** · Activity

- Formulating local-row WLS
- Designing b0 feature channels
- Mapping b0 output channels

**07:32:24.838** · Message from [supervised](Collaborators/supervised.md)

**07:32:24.839** · Message from [targets](Collaborators/targets.md)

**07:32:24.841** · Message from [supervised](Collaborators/supervised.md)

**07:32:57.589** · Activity

- Constructing group counts
- Building supervised features
- Designing feature memory

**07:33:20.304** · Activity

- Fitting the joint decoder
- Fitting a joint MLP
- Planning the source builder

**07:33:20.310** · Message from [targets](Collaborators/targets.md)

**07:33:20.311** · Message from [context](Collaborators/context.md)

**07:33:52.775** · Activity

- Implementing bigram projections
- Testing weighted log fit

**07:33:52.792** · Message from [targets](Collaborators/targets.md)

**07:34:22.732** · Activity

- Proceeding now

<details>
<summary>07:35:00.976 · Call 007 · submit_weights · Round 02</summary>

```json
{
  "request_id": "count02",
  "reason": "Hierarchically smoothed corpus bigrams projected into the tied output space, with a frequent-token nonlinear encoder and reduced-rank linear readout."
}
```

`source`

```python
import numpy as np, scipy.sparse as sp
from inference import zero_body, save_body
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rng=np.random.default_rng(103); E=np.load('/data/wte.npy'); P=np.load('/data/wpe.npy'); t=np.load('/train/tokens.npy',mmap_mode='r'); V=len(E); I=np.eye(768); B=zero_body(); cl=np.array([36,496]); slot=np.array([i for i in range(192) if i not in cl]); ns=len(slot); keep=np.ones(768);keep[cl]=0; keep[slot]=0
C=sp.csr_matrix((V,V),dtype=np.float32)
for i in range(0,len(t)-1,4000000):
 a=t[i:min(i+4000000,len(t)-1)];C+=sp.coo_matrix((np.ones(len(a),np.float32),(a,t[i+1:i+1+len(a)])),shape=(V,V)).tocsr()
C.sort_indices(); n=np.asarray(C.sum(1))[:,0].astype(float); f=np.asarray(C.sum(0))[0].astype(float); p=(f+1)/(f+1).sum(); order=np.argsort(-n); w=p**.65;w/=w.sum(); w=.50*w+.32*p+.18/V; mu=w@E; X=np.column_stack((E-mu,np.ones(V))); G=X.T@(w[:,None]*X)+np.diag(np.r_[np.full(768,.00008),1e-9]);D=X@np.linalg.inv(G); coef=(w[:,None]*D).astype('f'); y=np.log(p); base=y@coef
# Cluster successor vocabulary into broad embedding classes; common tokens have their own classes.
A=(E-E.mean(0)); A/=np.linalg.norm(A,axis=1)[:,None]+1e-8; anch=rng.choice(order[180:],480,replace=False,p=(lambda x:x/x.sum())(p[order[180:]]**.55)); groups=np.argmax(A@A[anch].T,axis=1); groups[order[:180]]=480+np.arange(180); K=660; Gs=sp.csr_matrix((np.ones(V,'f'),(np.arange(V),groups)),shape=(V,K)); cg=(C@Gs).toarray(); pg=np.bincount(groups,weights=p,minlength=K)+1e-14; gc=Gs.T@coef; alpha=12+.045*n; bb=3.+.12*cg; lg=(np.log1p(cg/(alpha[:,None]*pg))-np.log1p(cg/bb)).astype('f'); H=lg@gc+base; J=np.zeros((V,20),'i'); val=np.zeros_like(J,dtype='f'); L=C.copy()
for i in range(V):
 sl=slice(C.indptr[i],C.indptr[i+1]); j=C.indices[sl]; c=C.data[sl]; leaf=np.log1p(c*pg[groups[j]]/(bb[i,groups[j]]*p[j])); L.data[sl]=leaf; k=min(len(c),J.shape[1]);
 if k:
  s=np.argpartition(c,-k)[-k:];J[i,:k]=j[s]; val[i,:k]=c[s]/(n[i]+15)
H+=L@coef
for i in range(0,V,128):
 sl=slice(i,i+128);j=J[sl]; xx=X[j]; dd=D[j];u=xx@dd.transpose(0,2,1);ii=np.arange(j.shape[1]);u[:,ii,ii]+=1/(.6*val[sl]+1e-10); ci=val[sl]*(n[sl,None]+15); g=groups[j];target=y[j]+np.take_along_axis(lg[sl],g,1)+np.log1p(ci*pg[g]/(np.take_along_axis(bb[sl],g,1)*p[j])); r=target-(xx@H[sl,:,None])[:,:,0]; H[sl]+=(dd.transpose(0,2,1)@np.linalg.solve(u,r[:,:,None]))[:,:,0]
H=H[:,:768].copy(); prior=base[:768].copy(); H-=prior; del cg,lg,bb,D,X,L
# discriminant directions and linear projections use weighted conditional means
wi=n/n.sum(); hm=wi@H; H-=hm; prior+=hm; root=np.linalg.cholesky(G[:768,:768]); HH=(H@root).astype('f'); cov=HH.T@(wi[:,None]*HH); ev,evc=np.linalg.eigh(cov); vec=evc[:,-ns:][:,::-1]; Z=HH@vec; dec=np.linalg.solve(root.T,vec).T; Zstd=np.maximum(np.sqrt(wi@(Z**2)),.08);Z/=Zstd;dec*=Zstd[:,None]
# Stabilize layer norms with equal opposite clamping; make token-only features invariant to position PCs.
Ec=E.astype(float)-E.mean(1,keepdims=True); em=wi@Ec; pos=P-P.mean(1,keepdims=True); SVD=np.linalg.svd(pos,full_matrices=False)[2][:36]; offset=-P.mean(0); offset[cl[0]]=256;offset[cl[1]]=-256; B['blocks.0.attn_out.bias']=offset; scale=256*(2/768)**.5; F=[]; gates=[]
for layer in range(2):
 mask=np.ones(768) if layer==0 else keep.copy();mask[cl]=0; aa=np.vstack((SVD, np.ones(768)))*mask; proj=np.diag(mask)-aa.T@np.linalg.pinv(aa@aa.T)@aa; ee=(Ec-em)@proj; cv=ee.T@(wi[:,None]*ee)+.0005*I; vi,vu=np.linalg.eigh(cv); white=(vu/vi**.5)@vu.T; ex=ee@white; idx=order[:370] if layer==0 else order[370:910]; W=(white@ex[idx].T)/(np.sum(ex[idx]**2,axis=1)+1e-8); thresh=np.full(len(idx),.63); W*=11; bias=-11*thresh; nlin=240 if layer==0 else 100
 # CCA-like supervised linear & thresholded directions
 R=ex.T@(wi[:,None]*HH); U,sv,_=np.linalg.svd(R,full_matrices=False); raw=white@U[:,:nlin]; W=np.column_stack((W,raw));bias=np.r_[bias,np.full(nlin,8.)]; rem=768-len(bias); ix=rng.choice(120,rem,replace=True); sign=rng.choice([-1.,1.],rem); W=np.column_stack((W,white@U[:,ix]*(sign*2)));bias=np.r_[bias,np.full(rem,-.8)]; W=proj@W; z=(Ec-em)@W+bias; feat=(z*.5*(1+np.tanh(np.sqrt(2/np.pi)*(z+.044715*z**3)))).astype('f'); F.append(feat); gates.append((W,bias-em@W));
ff=np.column_stack(F); fm=wi@ff; ff=(ff-fm).astype('f'); std=np.maximum(np.sqrt(wi@(ff**2)),.08);ff/=std;Gf=ff.T@(wi[:,None]*ff); pred=np.linalg.solve(Gf+.0015*np.eye(1536),ff.T@(wi[:,None]*Z));pred/=std[:,None];
for i in range(2):
 q=f'blocks.{i}.';B[q+'ln2.weight'][:]=scale; W,bias=gates[i];B[q+'mlp_in.weight']=W.T;B[q+'mlp_in.bias']=bias; sl=slice(i*768,(i+1)*768);B[q+'mlp_out.weight'][slot]=(.55*pred[sl]).T; B[q+'mlp_out.bias'][slot]=-.55*fm[sl]@pred[sl]
# Linear decode of the latent channels; eliminate the scratch residual input using an explicit first-layer linear correction in future revisions.
q='blocks.2.';B[q+'ln2.weight'][:]=scale; B[q+'mlp_in.weight'][:ns,slot]=np.eye(ns);B[q+'mlp_in.bias'][:ns]=6; D2=dec/.55; D2[:,cl]=0; D2-=D2.mean(1,keepdims=True);D2[:,cl]=0; B[q+'mlp_out.weight'][:,:ns]=D2.T*12; B[q+'mlp_out.bias'][:]=-6*D2.sum(0)*12; B[q+'mlp_out.bias'][cl]=[16384,-16384];B['ln_f.weight'][:]=16384*(2/768)**.5/12; B['ln_f.weight'][cl]=0;B['ln_f.bias']=prior;save_body(B,'body.f32')
```

</details>

<details>
<summary>07:36:50.497 · Return 007 · submit_weights · Completed</summary>

```text
Wall time: 109.5177 seconds
Output:
```

```text
{"request_id":"count02","round":2,"remaining":48,"training_unlocked_round":1,"status":"running"}
```

</details>

**07:36:50.499** · Message from [targets](Collaborators/targets.md)

**07:37:17.184** · Activity

- Estimating layer activations
- Inspecting WPE signatures

**07:37:17.193** · Message from [targets](Collaborators/targets.md)

<details>
<summary>07:37:32.073 · Call 008 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "count02"
}
```

</details>

<details>
<summary>07:44:42.046 · Return 008 · run_python · Completed</summary>

```text
Wall time: 429.9772 seconds
Output:
```

```text
{"request_id":"count02","round":2,"remaining":48,"training_unlocked_round":1,"status":"completed","ppl":425.1460189230476}
```

</details>

**07:44:42.048** · Message from [targets](Collaborators/targets.md)

**07:44:42.049** · Message from [supervised](Collaborators/supervised.md)

**07:44:42.051** · Message from [context](Collaborators/context.md)

**07:44:42.053** · Message from [targets](Collaborators/targets.md)

**07:44:42.054** · Message from [targets](Collaborators/targets.md)

**07:44:42.055** · Message from [targets](Collaborators/targets.md)

**07:45:03.594** · Activity

- Computing categorized stats

**07:45:03.601** · Message from [supervised](Collaborators/supervised.md)

<details>
<summary>07:45:31.453 · Call 009 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 2
}
```

`code`

```python
import torch,numpy as np
from inference import Decoder
m=Decoder('/work/body.f32','/data','cpu',torch.float32);t=np.load('/train/tokens.npy',mmap_mode='r');torch.set_num_threads(4); from collections import Counter
S=[]; y=[]; xs=[];hx=[]; rng=np.random.default_rng(92)
for a in rng.integers(0,len(t)-1024,25):
 ids=torch.tensor(t[a:a+1024].astype('i8'));h=m.hidden(ids[None,:])[0,511:-1]; l=h@m.wte.T; yy=ids[512:]; prior=m.params['ln_f.bias']@m.wte.T; S.append(torch.stack([torch.nn.functional.cross_entropy(l,yy,reduction='none'),torch.nn.functional.cross_entropy(prior[None,:].expand(len(yy),-1),yy,reduction='none'),l.softmax(-1).max(-1).values,(l.softmax(-1)*(l-prior[None,:])).sum(-1)-(l-prior)[torch.arange(len(yy)),yy]],1).numpy());y.extend(yy.tolist()); xs.extend(ids[511:-1].tolist());hx.append((h-m.params['ln_f.bias']).std(1).numpy())
s=np.concatenate(S);print(s.mean(0),np.percentile(s,[5,25,50,75,95],axis=0));xs=np.array(xs);print([(k,s[xs==k].mean(0).round(2).tolist()) for k,f in Counter(xs).most_common(25)]);print(np.percentile(np.concatenate(hx),[0,25,50,75,99,100]));
```

</details>

<details>
<summary>07:45:31.460 · Call 010 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 2
}
```

`code`

```python
import base64,zlib;print(base64.b64encode(zlib.compress(open('/work/builder.py','rb').read(),9)).decode())
```

</details>

**07:45:31.461** · Message to [context](Collaborators/context.md)

<details>
<summary>07:45:45.235 · Return 009 · run_python · Completed</summary>

```text
Wall time: 13.7716 seconds
Output:
```

```text
[ 6.046652    7.699665    0.20441313 -0.28488895] [[ 0.53879674  3.05838418  0.0211885  -2.53946013]
 [ 2.64242339  4.94747734  0.09233698 -1.13973099]
 [ 5.96654725  7.87624884  0.15456928 -0.38921714]
 [ 9.03073525 10.31790161  0.24771504  0.56148934]
 [12.09716325 12.93900681  0.63894315  2.21931874]]
[(np.int64(262), [8.550000190734863, 9.65999984741211, 0.019999999552965164, -0.03999999910593033]), (np.int64(837), [6.659999847412109, 7.320000171661377, 0.10999999940395355, 0.03999999910593033]), (np.int64(764), [5.070000171661377, 8.029999732971191, 0.20999999344348907, -0.27000001072883606]), (np.int64(286), [6.349999904632568, 7.260000228881836, 0.36000001430511475, 0.05000000074505806]), (np.int64(290), [8.170000076293945, 8.579999923706055, 0.10999999940395355, 0.009999999776482582]), (np.int64(284), [6.369999885559082, 8.170000076293945, 0.20000000298023224, -0.30000001192092896]), (np.int64(628), [0.7400000095367432, 5.670000076293945, 0.6700000166893005, -0.3400000035762787]), (np.int64(257), [8.050000190734863, 9.609999656677246, 0.029999999329447746, -0.14000000059604645]), (np.int64(287), [6.269999980926514, 7.320000171661377, 0.33000001311302185, 0.11999999731779099]), (np.int64(796), [2.6700000762939453, 6.630000114440918, 0.5799999833106995, -0.15000000596046448]), (np.int64(2488), [0.7900000214576721, 6.059999942779541, 0.6299999952316284, -0.7599999904632568]), (np.int64(31), [7.840000152587891, 9.569999694824219, 0.05999999865889549, -0.1599999964237213]), (np.int64(366), [6.929999828338623, 7.360000133514404, 0.09000000357627869, 0.07999999821186066]), (np.int64(220), [0.25, 6.150000095367432, 0.8899999856948853, -0.8399999737739563]), (np.int64(198), [4.420000076293945, 7.53000020980835, 0.20000000298023224, -0.5099999904632568]), (np.int64(12), [0.05999999865889549, 7.119999885559082, 0.9399999976158142, -0.5799999833106995]), (np.int64(373), [6.730000019073486, 8.449999809265137, 0.09000000357627869, -0.029999999329447746]), (np.int64(319), [4.960000038146973, 6.610000133514404, 0.4099999964237213, -0.3100000023841858]), (np.int64(705), [2.640000104904175, 7.130000114440918, 0.699999988079071, -0.2199999988079071]), (np.int64(383), [8.670000076293945, 9.800000190734863, 0.019999999552965164, -0.009999999776482582]), (np.int64(82), [8.119999885559082, 8.619999885559082, 0.029999999329447746, 0.15000000596046448]), (np.int64(355), [4.409999847412109, 5.840000152587891, 0.20999999344348907, -0.3199999928474426]), (np.int64(326), [5.869999885559082, 6.920000076293945, 0.1899999976158142, -0.019999999552965164]), (np.int64(351), [6.039999961853027, 6.920000076293945, 0.25999999046325684, 0.14000000059604645]), (np.int64(357), [7.789999961853027, 9.319999694824219, 0.029999999329447746, -0.5199999809265137])]
[0.14290027 0.22917245 0.27479984 0.32068542 0.40781892 0.43067935]
```

</details>

<details>
<summary>07:45:45.661 · Return 010 · run_python · Completed</summary>

```text
Wall time: 0.4246 seconds
Output:
```

```text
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
```

</details>

**07:46:19.914** · Activity

- Designing a multi-context model
- Building context features
- Designing retrieval heads

**07:46:19.922** · Message from [context](Collaborators/context.md)

**07:47:08.152** · Activity

- Designing a corpus estimator
- Constructing feature map
- Exploring conditional decomposition

**07:47:21.648** · Activity

- Preparing teacher-vector regression
- Precomputing teacher features
- Inspecting calibration errors

**07:47:37.130** · Activity

- Mapping topics with LDA
- Estimating topic moments
- Computing context-target statistics

**07:47:37.140** · Message from [context](Collaborators/context.md)

**07:48:24.631** · Activity

- Estimating lag-feature histograms
- Designing sparse count model
- Estimating context values

<details>
<summary>07:48:24.730 · Call 011 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 2
}
```

`code`

```python
import numpy as np
from inference import schema
b={}; f=open('/work/body.f32','rb')
for n,s in schema().items(): b[n]=np.fromfile(f,'<f4',int(np.prod(s))).reshape(s)
print([(n,float(np.linalg.norm(a)),float(np.abs(a).max())) for n,a in b.items() if np.any(a)]);print(open('/work/diagnostics.py').read()[:4000])
```

</details>

<details>
<summary>07:48:25.249 · Return 011 · run_python · Completed</summary>

```text
Wall time: 0.5176 seconds
Output:
```

```text
[('blocks.0.attn_out.bias', 362.0391540527344, 256.0), ('blocks.0.ln2.weight', 362.03863525390625, 13.063945770263672), ('blocks.0.mlp_in.weight', 313.6638488769531, 4.046417236328125), ('blocks.0.mlp_in.bias', 182.909423828125, 10.041807174682617), ('blocks.0.mlp_out.weight', 16.985986709594727, 0.6547076106071472), ('blocks.0.mlp_out.bias', 19.01670265197754, 4.549559593200684), ('blocks.1.ln2.weight', 362.03863525390625, 13.063945770263672), ('blocks.1.mlp_in.weight', 278.9664306640625, 4.714728355407715), ('blocks.1.mlp_in.bias', 180.0336456298828, 10.339982032775879), ('blocks.1.mlp_out.weight', 17.046934127807617, 0.46425700187683105), ('blocks.1.mlp_out.bias', 8.770400047302246, 2.228560447692871), ('blocks.2.ln2.weight', 362.03863525390625, 13.063945770263672), ('blocks.2.mlp_in.weight', 13.82027530670166, 1.0), ('blocks.2.mlp_in.bias', 82.92164611816406, 6.0), ('blocks.2.mlp_out.weight', 277.83447265625, 32.17711639404297), ('blocks.2.mlp_out.bias', 23225.73046875, 16384.0), ('ln_f.weight', 1928.357177734375, 69.67437744140625), ('ln_f.bias', 11.765722274780273, 3.489912509918213)]
"""Inspect a supplied Decoder on a training window using the pinned inference equations."""
import torch
import torch.nn.functional as F

from inference import CONTEXT, HEADS, LAYERS, WIDTH


@torch.inference_mode()
def trace_hidden(model, ids):
    """Return final hidden states and named intermediate tensors; ids has shape [batch, time]."""
    batch, length = ids.shape
    if not 1 <= length <= CONTEXT:
        raise ValueError("A diagnostic window must contain 1 to 1024 tokens")

    def linear(x, name):
        return F.linear(x, model.params[name + ".weight"], model.params[name + ".bias"])

    def norm(x, name):
        return F.layer_norm(x, (WIDTH,), model.params[name + ".weight"],
                            model.params[name + ".bias"], eps=1e-5)

    x = model.wte[ids] + model.wpe[:length]
    signals = {"input": x}
    for i in range(LAYERS):
        p = f"blocks.{i}."
        signals[p + "ln1"] = norm(x, p + "ln1")
        packed = linear(signals[p + "ln1"], p + "qkv")
        q, k, v = packed.view(batch, length, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
        signals[p + "q"], signals[p + "k"], signals[p + "v"] = q, k, v
        heads = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        signals[p + "heads"] = heads
        branch = linear(heads.transpose(1, 2).reshape(batch, length, WIDTH), p + "attn_out")
        signals[p + "attn_out"] = branch
        x = x + branch
        signals[p + "post_attn"] = x
        signals[p + "ln2"] = norm(x, p + "ln2")
        hidden = F.gelu(linear(signals[p + "ln2"], p + "mlp_in"), approximate="tanh")
        signals[p + "gelu"] = hidden
        branch = linear(hidden, p + "mlp_out")
        signals[p + "mlp_out"] = branch
        x = x + branch
        signals[p + "post_mlp"] = x
    return norm(x, "ln_f"), signals

```

</details>

**07:49:00.689** · Activity

- Evaluating alternate clamp coordinates
- Inspecting rare position columns

<details>
<summary>07:49:00.899 · Call 012 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as n
P=n.load('/data/wpe.npy'); E=n.load('/data/wte.npy'); pc=P-P.mean(0);s=pc.std(0)/E.std(0);i=n.argsort(s)[::-1][:20];print(i,s[i],pc.std(0)[i]);print(P[500:508,i[:8]]);print(P[::32,i[:4]])
```

</details>

<details>
<summary>07:49:01.633 · Return 012 · run_python · Completed</summary>

```text
Wall time: 0.7258 seconds
Output:
```

```text
[496 430  36 374 314 361 724 479 720 762 525 623 459 107 271 497 503 420
 167 213] [684.44275   432.58496   214.62291    56.10844    31.585865   11.445739
  11.071002    9.765126    9.132048    8.471309    8.334059    8.151924
   8.079785    8.077424    7.639867    7.571075    7.2614183   7.1681647
   7.085458    6.7929964] [0.5776044  0.54517853 0.38231727 0.5846931  0.5616702  0.6109371
 0.61234486 0.52159095 0.5565948  0.5817287  0.5654836  0.54328316
 0.5848705  0.30959618 0.41465747 0.575972   0.41430444 0.51821345
 0.42893636 0.4850085 ]
[[ 0.81694937  0.8455116  -0.6804907   0.79690695  0.00319062  0.661652
   1.2532566  -0.06632355]
 [ 0.82428324  0.83934444 -0.67472035  0.8017973  -0.00544213  0.64794445
   1.2592181  -0.0701864 ]
 [ 0.8323656   0.8240698  -0.6771835   0.81057155 -0.00962661  0.64316094
   1.2460399  -0.08046063]
 [ 0.8372232   0.8153422  -0.6750243   0.81347644 -0.01875976  0.6340475
   1.2407379  -0.08442456]
 [ 0.8485293   0.8066203  -0.686497    0.8219555  -0.02587997  0.62042075
   1.24157    -0.08795496]
 [ 0.85353017  0.8023628  -0.6857388   0.8272093  -0.03031833  0.6165623
   1.2323853  -0.09702681]
 [ 0.8614087   0.78798276 -0.6816956   0.83808744 -0.03705114  0.60158527
   1.2172564  -0.10372972]
 [ 0.8691375   0.78840405 -0.6986831   0.8425058  -0.04223438  0.5958176
   1.2184336  -0.10995145]]
[[-0.19425207 -0.0907406  -0.75253856 -0.5051156 ]
 [-0.04786503  0.15448928 -0.19352189 -0.12256426]
 [ 0.54658926  0.46482566  0.04323757  0.2852267 ]
 [ 0.5762206   0.12375659  0.18802191  0.6798308 ]
 [ 0.17614579 -0.09936555  0.36143252  0.28015494]
 [-0.08963537 -0.41281286  0.46556827 -0.00324888]
 [-0.31072998 -0.7771663   0.5507232  -0.24231564]
 [-0.561087   -0.71682733  0.6541745  -0.5682694 ]
 [-0.77771264 -0.38551906  0.5722087  -0.95787907]
 [-0.76754    -0.13436002  0.4186096  -0.8198438 ]
 [-0.45036688  0.05827558  0.21587664 -0.4542068 ]
 [-0.15964958  0.24644938  0.02290783 -0.17086162]
 [ 0.07494634  0.46719506 -0.14932777  0.06148153]
 [ 0.27895826  0.6960765  -0.2879712   0.27004984]
 [ 0.46191746  0.9149612  -0.45693427  0.45856732]
 [ 0.6708723   1.016661   -0.59971225  0.6640284 ]
 [ 0.9075463   0.7272555  -0.69693893  0.8772653 ]
 [ 1.1460485   0.42845225 -0.71153766  1.0646677 ]
 [ 1.2206765   0.20607692 -0.6297994   0.89884657]
 [ 0.9340779   0.02351194 -0.48537266  0.6113377 ]
 [ 0.6014056  -0.1399255  -0.32536444  0.33262303]
 [ 0.29309022 -0.32806227 -0.17757091  0.07743546]
 [ 0.03725537 -0.55038524 -0.0410981  -0.15903307]
 [-0.16894418 -0.79752004  0.08135187 -0.36347228]
 [-0.36925185 -1.049944    0.19344564 -0.5657325 ]
 [-0.579985   -0.92298955  0.309452   -0.7909739 ]
 [-0.8157016  -0.58998495  0.35985732 -1.0586444 ]
 [-0.86254096 -0.28222573  0.3326819  -1.0448309 ]
 [-0.56422615 -0.02849725  0.18845339 -0.60356146]
 [-0.25942025  0.2261243   0.01199652 -0.22573912]
 [ 0.02339125  0.5046136  -0.16134948  0.1018658 ]
 [ 0.2824973   0.7051438  -0.24300657  0.44870245]]
```

</details>

**07:49:36.709** · Activity

- Evaluating positional encodings
- Building compressed topic scaffold
- Designing topic scratch paths

**07:49:54.024** · Activity

- Preparing topic input
- Computing generalized eigenvectors
- Clustering prefix windows

**07:50:11.645** · Activity

- Comparing topic-count approaches
- Fitting weighted topic projections
- Planning LSH partitions

**07:50:11.654** · Message from [context](Collaborators/context.md)

**07:50:48.458** · Activity

- Assessing round-three topic
- Fitting topic density ratios
- Fitting topic log-ratio maps

**07:51:02.996** · Activity

- Designing projection experiment
- Preparing compressed bigram script
- Building corrected read matrix

**07:51:03.012** · Message from [supervised](Collaborators/supervised.md)

**07:51:41.279** · Activity

- Building revised bigram basis
- Precomputing context sums
- Preparing token chunks

**07:51:41.285** · Message from [context](Collaborators/context.md)

**07:51:41.287** · Message from [supervised](Collaborators/supervised.md)

**07:51:41.289** · Message from [context](Collaborators/context.md)

**07:52:21.320** · Activity

- Computing article topic priors
- Building disjoint target blocks
- Scoring topic prototypes

**07:52:33.919** · Activity

- Preparing 128 evaluation chunks
- Writing third builder

<details>
<summary>07:52:33.977 · Call 013 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 2
}
```

`code`

```python
import base64,zlib; s=open('/work/builder.py').read();print(s[:140]);print(base64.b64encode(zlib.compress(s[:s.index('# Cluster successor')].encode())).decode())
```

</details>

<details>
<summary>07:52:34.637 · Return 013 · run_python · Completed</summary>

```text
Wall time: 0.4113 seconds
Output:
```

```text
import numpy as np, scipy.sparse as sp
from inference import zero_body, save_body
from scipy.special import ndtr
from threadpoolctl import t
eJxlUl1r2zAUffev8FukWHHsps3aBEFYG8pexh5GCIRgVFtORa0PJLme9+t3ZS9ZWAwyuuec+6krpNHWx6qVpo+Zi5UhsSuF6VNnmHU8YM5EtdUyFqrmlquSx2L0+s2tLt501YMP++TDdZSeQ/BSsOYsV5W3I+3fLWeV0bop/YX+BxaNkMK76AZB9ziy6kSVSS1TlZZpxWvWNr4AFOXZAq/jbWAbzSo0mVfMs3nneapMPwHuxw1nLpy/4rxlQs29/uDKDTyRkplC6orTiQ3qHW24Qlu4fQt+vOfoy/IRzK/0MhUEZtkEmlnLenRYLMn90/IIsGu0vyJEXGsbC5hwDH2dOMqf7nAsaoCU9gEum+Cm3JA2eIP1wbkJQbTibswekANIaTayh6AEK3qmzqSls4Vk3opfCO3IDpPK94aHCDX07Rd3OPqvjIyEdB7PcnKfDR9eRTGj/iBWUigkkr/wRYeP6+dkSKb1Jdm5xiBimFwlJIgRCJbkKzjJyB8xJu6dQWVDlTj1GipHOHpOHexJIVQlSogW5jHM0I1TBLqVKMf4sCLZEeDQHRoygbS+lWYgvRUaiuokx/PhP+gA1LbidnywUygCzRSgHTXTabp8WHdz2p2lHU0fsmmXpIu7qUnS/HG+W8eypd1mu473IUapm1aqwnlWfiC0ncmWnCcE7UKIV7pPf25QB418B/g43eMEFJVgpzBLWxzCCNumCa9O0vAAj5jkfPYES/JC95uwyUKx5pQK9Ylewx5qXtOriC/43PekDvvcj9t/QgaMN+Y47TfBJ/oDUzJWlg==
```

</details>

**07:53:14.945** · Activity

- Preparing bigram topic runtime
- Reserving topic feature slots
- Whitening topic features

**07:53:14.957** · Message from [context](Collaborators/context.md)

**07:53:49.707** · Activity

- Preparing bigram deattenuation fit
- Preparing projected slot basis

**07:53:49.712** · Message from [targets](Collaborators/targets.md)

<details>
<summary>07:55:11.095 · Call 014 · submit_weights · Round 03</summary>

```json
{
  "request_id": "topic03",
  "reason": "Add a long-context topic estimator: aggregate prefix embeddings, estimate topic-conditioned lexical priors from future token counts, and distill them by closed-form regression. Refine the bigram readout and calibrate its prior."
}
```

`source`

```python
import numpy as np,scipy.sparse as sp
from inference import zero_body,save_body
from threadpoolctl import threadpool_limits
threadpool_limits(4)
from scipy.special import ndtr
rng=np.random.default_rng(314);E=np.load('/data/wte.npy');P=np.load('/data/wpe.npy');t=np.load('/train/tokens.npy',mmap_mode='r');V=len(E);d=768;I=np.eye(d); B=zero_body(); cl=np.array([766,767]);slot=np.arange(200); ts=np.arange(240,432);nt=len(ts);ns=len(slot);scale=1024*(2/d)**.5
C=sp.csr_matrix((V,V),dtype='f')
for i in range(0,len(t)-1,4000000):
 a=t[i:min(i+4000000,len(t)-1)]; C+=sp.coo_matrix((np.ones(len(a),'f'),(a,t[i+1:i+1+len(a)])),shape=(V,V)).tocsr()
n=np.asarray(C.sum(1))[:,0].astype(float); f=np.asarray(C.sum(0))[0].astype(float);p=(f+1)/(f+1).sum();wi=n/n.sum();order=np.argsort(-f); w=p**.65; w=.5*w/w.sum()+.32*p+.18/V; mu=w@E; X=np.column_stack((E-mu,np.ones(V)));G=X.T@(w[:,None]*X)+np.diag(np.r_[np.full(d,.00008),1e-9]);D=X@np.linalg.inv(G);coef=(w[:,None]*D).astype('f');y=np.log(p);base=y@coef
A=E-E.mean(0);A/=np.linalg.norm(A,axis=1)[:,None]+1e-8;ai=rng.choice(order[180:],512,replace=False,p=(lambda x:x/x.sum())(p[order[180:]]**.55)); groups=np.argmax(A@A[ai].T,axis=1);groups[order[:180]]=512+np.arange(180);Gs=sp.csr_matrix((np.ones(V,'f'),(np.arange(V),groups)),shape=(V,692));pg=np.bincount(groups,weights=p,minlength=692)+1e-14;gc=Gs.T@coef
# Analytic per-condition decoder: group smoothing, sparse log-likelihood table, conditional weighted projection.
def teacher(C,frac=.04,leafscale=.1,strength=.65):
 C=C.tocsr();C.sort_indices();N=np.asarray(C.sum(1)).ravel().astype(float);cg=(C@Gs).toarray();alpha=10+frac*N;bb=3+leafscale*cg;lg=(np.log1p(cg/(alpha[:,None]*pg))-np.log1p(cg/bb)).astype('f');H=lg@gc+base;J=np.zeros((len(N),24),'i');val=np.zeros(J.shape,'f');L=C.copy()
 for i in range(len(N)):
  sl=slice(C.indptr[i],C.indptr[i+1]);j=C.indices[sl];c=C.data[sl];L.data[sl]=np.log1p(c*pg[groups[j]]/(bb[i,groups[j]]*p[j]));k=min(len(c),J.shape[1]);
  if k:
   s=np.argpartition(c,-k)[-k:];J[i,:k]=j[s];val[i,:k]=c[s]
 H+=L@coef
 for i in range(0,len(H),128):
  sl=slice(i,i+128);j=J[sl];xx=X[j];dd=D[j];u=xx@dd.transpose(0,2,1);ii=np.arange(j.shape[1]);ci=val[sl];u[:,ii,ii]+=(N[sl,None]+15)/(strength*ci+1e-9);g=groups[j];yt=y[j]+np.take_along_axis(lg[sl],g,1)+np.log1p(ci*pg[g]/(np.take_along_axis(bb[sl],g,1)*p[j]));r=yt-(xx@H[sl,:,None])[:,:,0];H[sl]+=(dd.transpose(0,2,1)@np.linalg.solve(u,r[:,:,None]))[:,:,0]
 return H[:,:768]-base[:768]
H=teacher(C);hm=wi@H;H-=hm;prior=(base[:768]+hm)*.92; root=np.linalg.cholesky(G[:d,:d]);HH=(H@root).astype('f');eig,vec=np.linalg.eigh(HH.T@(wi[:,None]*HH));vec=vec[:,-ns:][:,::-1];Z=HH@vec;dec=np.linalg.solve(root.T,vec).T;zs=np.maximum(np.sqrt(wi@(Z**2)),.06);Z/=zs;dec*=zs[:,None];dec*=1.15
# Helpers for token and context feature calculations.
P0=P-P.mean(0); Ec=E.astype(float); em=wi@Ec; pcs=np.linalg.svd(P,full_matrices=False)[2][:40]; offset=-P.mean(0); offset[cl]=[1024,-1024]; B['blocks.0.attn_out.bias']=offset
allix=np.arange(d)
def clean(ix):
 u=np.column_stack((pcs[:,ix].T,np.ones(len(ix))));pp=np.zeros((d,len(ix)));pp[ix]=np.eye(len(ix))-u@np.linalg.pinv(u);return pp
def gel(z):return z*.5*(1+np.tanh(.79788456*(z+.044715*z**3)))
def invroot(m):
 e,u=np.linalg.eigh(m);return (u/np.maximum(e,1e-12)**.5)@u.T
def ridge(A,Y,pw,lam):
 M=pw@A;F=(A-M).astype('f');s=np.maximum(np.sqrt(pw@(F**2)),.03);F/=s; ym=pw@Y; R=np.linalg.solve(F.T@(pw[:,None]*F)+lam*np.eye(F.shape[1]),F.T@(pw[:,None]*(Y-ym)))/s[:,None];return R,ym-M@R
left=np.setdiff1d(allix,np.r_[slot,cl]);free=np.setdiff1d(left,ts);Pfree=clean(free);N=np.zeros((d,ns));N[slot]=np.eye(ns);U=np.vstack((P0,8*np.ones(d)));N[free]=-np.linalg.solve(U[:,free].T@U[:,free]+.05*np.eye(len(free)),U[:,free].T@U[:,slot]); gain=1.3;Zt=Z-(Ec+offset)@N/gain;F=[];parts=[]
for l in range(2):
 ix=np.setdiff1d(allix,cl) if l==0 else left; pr=clean(ix); ee=(Ec-em)@pr; wh=invroot(ee.T@(wi[:,None]*ee)+.0005*np.eye(len(ix))); ex=ee@wh; A0=pr@wh;ids=order[:370] if l==0 else order[370:850]; W=(A0@ex[ids].T)*11/(np.sum(ex[ids]**2,axis=1)+1e-8); bias=np.full(len(ids),-6.6);U,sv,_=np.linalg.svd(ex.T@(wi[:,None]*HH),full_matrices=False);k=100 if l==0 else 30;W=np.column_stack((W,A0@U[:,:k]));bias=np.r_[bias,np.full(k,6.)];rem=d-len(bias); ii=rng.choice(160,rem);W=np.column_stack((W,A0@U[:,ii]*rng.choice([-2.,2.],rem)));bias=np.r_[bias,np.full(rem,-.85)];F.append(gel((Ec-em)@W+bias).astype('f')); q='blocks.%d.'%l;B[q+'ln2.weight'][:]=scale;B[q+'mlp_in.weight']=W.T;B[q+'mlp_in.bias']=bias-(em+offset)@W
F.append(((Ec-em)@Pfree).astype('f')); R,bias=ridge(np.column_stack(F),Zt,wi,.0014)
for l in range(2):
 q='blocks.%d.'%l;B[q+'mlp_out.weight'][slot]=gain*R[l*d:(l+1)*d].T
N[free]+=gain*(Pfree@R[1536:])[free]; readbias=bias-(em+offset)@Pfree@R[1536:]; del F,HH
# Topic sufficient statistics from the causal prefix and disjoint following bags.
pr=clean(left); ew=(Ec-em)@pr;wh=invroot(ew.T@(wi[:,None]*ew)+.001*np.eye(len(left))); eig0,u0=np.linalg.eigh(ew.T@(wi[:,None]*ew)); pp=pr@wh@u0[:,-320:]; et=((Ec-em)@pp).astype('f'); bs=64; step=2048; blocks=t[:len(t)//step*step].reshape(-1,step)[:,:1024].reshape(-1,bs);nb=len(blocks);ix0=np.tile(np.arange(16),nb//16)>=8
YY=sp.csr_matrix((np.ones(nb*bs,'f'),blocks.reshape(-1).astype('i'),np.arange(0,(nb+1)*bs,bs,dtype='i')),shape=(nb,V));YY.sum_duplicates();bmean=(YY@et).reshape(-1,16,320)/bs;prefix=bmean.cumsum(1)[:,:15,:]/np.arange(1,16,dtype='f')[None,:,None];ctx=prefix[:,7:,:].reshape(-1,320).copy();Yb=YY[ix0];del bmean,YY,prefix; cm=ctx.mean(0);ctx-=cm;cv=ctx.T@ctx/len(ctx);ev,u=np.linalg.eigh(cv); L=u[:,-nt:]/np.sqrt(ev[-nt:]+.00015);T=(ctx@L).astype('f');Tmat=pp@L;toff=-(em+offset)@Tmat-cm@L
# Partition prefix vectors by angular similarity on persistent topic axes; average outcome counts in each partition.
K=3072; A=T[:,-80:].copy()*np.maximum(ev[-80:],1e-8)**.27;A/=np.sqrt((A**2).sum(1,keepdims=True)+1e-8);cent=A[rng.choice(len(T),K,replace=False)];lab=np.concatenate([(A[k:k+2048]@cent.T).argmax(1) for k in range(0,len(T),2048)]);lc=np.bincount(lab,minlength=K).astype(float);pool=sp.csr_matrix((np.ones(len(T),'f'),(lab,np.arange(len(T)))),shape=(K,len(T)));Cb=(pool@Yb).tocsr();hb=teacher(Cb,.09,.18,.45);del Cb,Yb,A;pw=lc/lc.sum();ct=(pool@T)/np.maximum(lc[:,None],1);U,_,_=np.linalg.svd(ct.T@(pw[:,None]*(hb@root)),full_matrices=False); kk=220;dirs=U[:,rng.choice(75,kk)]*rng.choice([-1.,1.],kk);Wt=np.column_stack((np.eye(nt),dirs*1.3));bt=np.r_[np.full(nt,7.),np.full(kk,-.7)];ntf=len(bt); TF=np.zeros((K,ntf));
for k in range(0,len(T),4096):
 z=gel(T[k:k+4096]@Wt+bt).astype('f');TF+=pool[:,k:k+len(z)]@z
TF/=np.maximum(lc[:,None],1);Rt,tbias=ridge(TF,hb,pw,.022);topicgain=.88
q='blocks.2.';B[q+'ln1.weight'][:]=scale; B[q+'qkv.weight'][1536:1536+nt]=Tmat.T; B[q+'qkv.bias'][1536:1536+nt]=toff; B[q+'attn_out.weight'][ts,:nt]=4*np.eye(nt); B[q+'ln2.weight'][:]=scale; B[q+'mlp_in.weight'][:ns]=N.T/gain;B[q+'mlp_in.bias'][:ns]=6+readbias;B[q+'mlp_in.weight'][ns:ns+ntf,ts]=Wt.T/4;B[q+'mlp_in.bias'][ns:ns+ntf]=bt;read=np.vstack((dec,Rt*topicgain));oc=-6*dec.sum(0)+tbias*topicgain
# Final norm made nearly linear; preserve readout means using spare dims.
fin=18.; read[:,cl]=0;read-=read.mean(1,keepdims=True); oc[cl]=0;oc-=oc.mean();B[q+'mlp_out.weight'][:,:len(read)]=fin*read.T;B[q+'mlp_out.bias']=fin*oc; B[q+'mlp_out.bias'][cl]=[32768,-32768];B['ln_f.weight'][:]=32768*(2/d)**.5/fin;B['ln_f.weight'][cl]=0;B['ln_f.bias']=prior;save_body(B,'body.f32')
```

</details>

<details>
<summary>07:58:11.269 · Return 014 · submit_weights · Completed</summary>

```text
Wall time: 180.1700 seconds
Output:
```

```text
{"request_id":"topic03","round":3,"remaining":47,"training_unlocked_round":1,"status":"running"}
```

</details>

**07:58:11.270** · Message from [targets](Collaborators/targets.md)

**07:58:11.272** · Message from [targets](Collaborators/targets.md)

**07:58:11.274** · Message from [context](Collaborators/context.md)

**07:58:11.275** · Message from [context](Collaborators/context.md)

**07:58:30.686** · Activity

- Querying local round4 progress

**07:58:30.694** · Message from [targets](Collaborators/targets.md)

<details>
<summary>07:58:44.927 · Call 015 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "topic03"
}
```

</details>

<details>
<summary>08:58:28.338 · Return 015 · run_python · Failed</summary>

```text
Wall time: 329.8778 seconds
Output:
```

```text
H100 gateway unavailable. Check the operator SSH connection and retry.
```

</details>

**08:58:28.342** · Received [supervised · reply 1](Collaborators/supervised.md#reply-1)

**08:58:28.344** · Message from [targets](Collaborators/targets.md)

**08:58:28.346** · Message from [targets](Collaborators/targets.md)

**08:58:28.347** · Message from [targets](Collaborators/targets.md)

**08:58:28.349** · Received [targets · reply 1](Collaborators/targets.md#reply-1)

**08:58:28.350** · Received [context · reply 1](Collaborators/context.md#reply-1)

<details>
<summary>08:58:38.977 · Call 016 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "topic03"
}
```

</details>

<details>
<summary>08:58:39.566 · Return 016 · run_python · Failed</summary>

```text
Wall time: 0.5785 seconds
Output:
```

```text
H100 gateway unavailable. Check the operator SSH connection and retry.
```

</details>

<details>
<summary>08:58:49.023 · Call 017 · run_python · data</summary>

```json
{
  "mode": "data"
}
```

`code`

```python
import time;print(time.time())
```

</details>

<details>
<summary>08:58:50.334 · Return 017 · run_python · Failed</summary>

```text
Wall time: 1.3084 seconds
Output:
```

```text
H100 gateway unavailable. Check the operator SSH connection and retry.
```

</details>

**08:59:12.644** · Activity

- Waiting on gateway recovery
- Retrying gateway progress

<details>
<summary>08:59:12.721 · Call 018 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "topic03"
}
```

</details>

<details>
<summary>08:59:13.213 · Return 018 · run_python · Failed</summary>

```text
Wall time: 0.4867 seconds
Output:
```

```text
H100 gateway unavailable. Check the operator SSH connection and retry.
```

</details>

**08:59:26.332** · Activity

- Waiting on host connection

### 08:59:26.424 · Progress

Round 2 reduced training perplexity to **425.15** using corpus bigram statistics. I’ve submitted a third round that also estimates topic from the preceding text. The H100 gateway disconnected before returning its score, so I’ll retry the registered request rather than spend another evaluation.

**08:59:50.835** · Activity

- Checking clock recoverability
- Tuning token self-penalty
- Precomputing lag features

**09:00:11.422** · Activity

- Calibrating readout weights
- Defining soft token gates
- Estimating smoothed trigram shifts

**09:00:34.127** · Activity

- Defining class-wise smoothing priors
- Computing sparse H_delta corrections

**09:00:45.732** · Activity

- Assessing b1 input nullspace
- Checking branch connection

<details>
<summary>09:00:45.777 · Call 019 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "topic03"
}
```

</details>

<details>
<summary>09:00:46.675 · Return 019 · run_python · Failed</summary>

```text
Wall time: 0.8929 seconds
Output:
```

```text
H100 gateway unavailable. Check the operator SSH connection and retry.
```

</details>

**09:01:05.235** · Activity

- Waiting for final score
- Checking gateway progress

<details>
<summary>09:01:05.326 · Call 020 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "topic03"
}
```

</details>

<details>
<summary>09:01:06.182 · Return 020 · run_python · Failed</summary>

```text
Wall time: 0.8470 seconds
Output:
```

```text
H100 gateway unavailable. Check the operator SSH connection and retry.
```

</details>

**09:01:40.259** · Activity

- Waiting for network recovery
- Deriving local feature algorithm
- Designing short-history features

**09:02:05.426** · Activity

- Fitting group trigram logits
- Implementing context gates
- Building centered inputs

**09:02:25.820** · Activity

- Scoring round-four lag heads
- Learning top interaction features

<details>
<summary>09:02:26.165 · Call 021 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "topic03"
}
```

</details>

<details>
<summary>09:02:26.475 · Return 021 · run_python · Completed</summary>

```text
Wall time: 0.2038 seconds
Output:
```

```text
{"request_id":"topic03","round":3,"remaining":47,"training_unlocked_round":1,"status":"completed","ppl":322.598613779488}
```

</details>

**09:02:42.256** · Activity

- Building round 4

**09:02:44.450** · Follow-up to [context](Collaborators/context.md)

**09:02:44.452** · Follow-up to [targets](Collaborators/targets.md)

**09:02:44.465** · Follow-up to [supervised](Collaborators/supervised.md)

<details>
<summary>09:02:44.477 · Call 022 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 3
}
```

`code`

```python
import base64,zlib,lzma;s=open('/work/builder.py','rb').read();print(len(s),len(zlib.compress(s,9))); print(base64.b85encode(zlib.compress(s,9)).decode())
```

</details>

<details>
<summary>09:02:44.843 · Return 022 · run_python · Completed</summary>

```text
Wall time: 0.3619 seconds
Output:
```

```text
7463 3550
c-nng|8v^7691jQ!ZUB)L^86$gb<2GZ^-qM@~*v3r^8*FdOR6p3vltbvrK^e^>0_k#*p-N8e^o@YIn6?J}aUm&x+DWw@H35d}X9LQ$ds;Y?b?kk~pOD&a%i7BTARDkZB-|s9N+Qi|lEUg$JhmXQ|&R%5q&uKg_c%4$8QuJ`Fy_Q4*D^^J;_)X~m!xK?afEFi69)=oINnq`6)AX_zH;D3|^=E}vkOTsuR`?{PBD{E%GrLcjETyHeU|ez>Ci%d4rpo+?{YW#LC@ugo?wReG8wiJw0uSt!L-0mOfcSf=Ej@=)B4#{9pyRvsh?DK~x-jZFxA4Pu=1i^4w;_jWX5x1(E+ausJ~HQ}c#Ne2Bs(3Yw_H0-nC^?>rU)Vq}mUX^~u#lRx)V=0{eU}%y-FQlev-*ny!mD_<To)W(-qCFvhv%e_|%R>&LFR#G1Sz$zQjz+ahpK0FIa@er1|Itau@I~oHlO#$>)IAP2bkyU<`>x(5%bIOK?ktsxAeB!UZpDbtfKAt#z+bnT@F-<!?Sn8{Flv_>2uo-u)talyPVa5CO^8FOJ7IkfhEaU7gwp}Fjpb|7K9Ig5%mrC?9oo}RO-A`H5@|0ze#weZ7L~<U3cQP0OJKhfIaqRZgKzeYx$EsJ@~(Y7F!QeMjC+4`BiV}G^qw2vaea`*+a!Hbr5|hvxwn!ntL*_gQvN}Fx93x`19d*bsAqnsT_6Y}e}#rCo?Lh?w{c8DW}~sklsVFR2Y&Lq_&!C)j8Z>d*-`pTK2RQHaw%Huey6qSXm@_7TzN%u$``(p;xNS(ojY-F-P?)uQ!p66>xmQNG%FHv$NYVyghOk_T@Yf-{YXG;*}*!C0!g&dTxZ;$c<ja*utMgsA4u`w$4WA=dF&^P&^PvzeQ#e`j*{GME%VS(Z@?_Zs>rta(dSo*zbALoJJ*jqdtOVzE0W{#39R=#0o!&@aROstVRh;E%>f*J@w5Qqq2k*1#nHO~NR;cuvWU_k+omO{$k<Lst2M-C&LASdk5}bdAU&GL8S+&iJ}5X}ZR39#cVN&%83jfz3oFRdFe;-gH9{Fc`Y0xq(uPX1tXxOwiW$c&3kPP!(MHD6I?F<%^cS&YM#BJdU?qnPjl9Ty$^b|04x~S$lzy<51$obwg&zpJKZI!YmsNtW9j3~nk{a9^!~4B>Uk4tC00P&4ieQ@n%tiU<HzN_U?X!#ty@;`3CCK~f2Ze!Lt)SeG^R*9osf)sxpZQ`TuDgvqX0YNhtg2kp$w{#45xt~w=X^z})t+B0=(&f_M7)}=f-ZVD{{scaoU4dVKc6WZ3?T(YK=|y(r`bPjecak1_$RPIkmVq7$GFIe6%#a+p<<z8bo=)ZdtqJ{Zsf7kd)I*w{VDVSn$K0S#{>9|#YKPl)Vzw5Mxdd4bnKs=*CUIC8?n=XnZpyjaU(DTqcj0!N8w%E5d@2t#s&p6>hJ+4Dz&4KfLR;rTAPW-{{X&|jVFG(%0pWmzXtHNW6ZkZQ{}YAn?+#;NoX)WH$%igXBY&f|IqsF_u@N9%fnFoj-Okx-%rEPh7y{pJX6SQz#x#Ls8!p3wv-7Xfs!G!Ex14gTSQ)0kk2qwr=c6j;<Xc-L4<+#4swHNY{n0zIKU_7h0@>1CqK^8)e~kB60eXsTY(ha(-}ni5Wx6vtbp^VSJY=wh(l=+&~1id9X%BjB~~bogDCSGinp@2%Hn59wye<0Dh@S^j#0>RTcpMe2LM!f7CN`9Upq6=ggE8vMC_vJjL$5wPIz8KSs}=YxVuiMX}=qAqsS_Zaoipfcr4ZCKt8yWkWE6c{cI-4Y>IT}@db&7J<FiA7*h|K&2$-ynn<0^z%)n*e=umJYT}{%6U*`V4>6lfVS<NeoGL5eo{;8Yn%Z;zqP-X@K$Jkbfmihplw;76{4h;O%up3al>g|77lqtR_^f59zB{&a1G#r5W5~Kn`?H2`24F<Yp{3lH#!~uVVrf7c3bwJ2!J_QWm%jL7eQC;~aUY2LOUNO$$?pSh<bi7I@*I*c3@dk4cOV5+g^;=fFvJjC!^oCPB}>uXq8f4oND40EH)i1zXn%9B7I7AAl-;-evP_?{Z3*SbS67~>7IpkMj`pok3aKsuL5$3!J%;P{H6{VEF}C(tTH8<!79c>$^HvTGSu+C@E-b3yZ9Q&nTV9<bDA_`URQ{XiTAmdYix)aM4!%IeH;Ge4XSyc#?YrCYcz821$x9c?)$rE2F<(sc8urx7fhT$hNl+ijwwIomH2aZlujM)tag#I9SeQ<?_FQu-q7W=~#~xX}V}MVP>7OFsP4D=FAa~ZE=idLOGXgbvsGaee@`s*K+&Co2=8+p;UwQZg#!7wyX%DmuTboByKAbWjyQCzK)*%5)^iEEGRQ4-7B-WqPubo&fb!dY}gwb;8ghcxVtI#C&2MoN6@?|0AIUTNK*h_rTbCuuV>#_1TPLKjV;-59I#sOfA|Ak+kkAC%~&&Fo$P$AVTkeMf}OMCnU%IGQ3wt0uczcE|hr3Invl2!|WfD!sKi1lm!qZB_ZavyZ7sG!r&J)DE%bUluxP{E7tb>dT58{oND!E<T1Af{MSV<Gy6j1i52nIPH=(F7J`0YHlPfh7|<%?oG`)}nS(DK8QuXwgL^f2Ld&Qij|MDW|(NH}3i(FYql2l{iA&>)XC}E=n~4<CF0XCX{dBvi+&tyRZrjL`}!hRSc2ZaTNTtM$j6=!>*V`MBQd+X+lMrHL@YG{>9WYd%DPLa{oHnznSU)r#Suoxy;vn{_S-Z`o=(TJWl{2V2N5J@K}6hwR9UcvMKs}B0>vA#aU1xI%`CnQ6HKQNCf|HBY+ZSYmI9SY&Nhxz3~4?0MpE}$2TCwgYD<JOhbYhtv>#5T`f{OYk++Jh&p@!JG8I<9rNGZf4Wz3I<PC`eg!4L6B-3qQ%Rfy@NQ<sHz<YeiDTx+4~xj8arSSWMyf_69nO~$ePvq1D*s(t>4CBzCEG>Vaymo$X0*Jm5{ieFsZpy+5*UHzS2s4p35lWSHbZdF&M_f$t7)R;oPKqko9od85R{$-tRnqT%lb;$^939lsn~d6vl*28d6q+;rMAmu6htyD4N$C%6f|D|0jf(VtoB<4%~M{;Wwh6LAdJ+{ECTXn7RT8RnlNMGuK)@(;f~Rdk-BRKd^_HEm+`*S@$R(4T{F=EAFcXq+rO+~Z!rOCsKq)dOt*c6RM&$(Y7GdYIqEz=uUE!GiP4aQ_A(cP{%{N<`p`t_PO590UJoZte0X*tb?qS*c7`(75L5$@_RIpWn-==IsbU5Yey?>Xqgb}uX=g-Py6E-b^FLzTd3^j;C!Q|Mg{r#oqfec-J1GQR8#^)YL*u?cSAv!B|9FoDG)?QCF7O_SKR#mqdkVKX^eKL+JJ|&SE<qk2r{G6z-JB5vv(nx|@yacPCbffYQnkC<A~$T}^;&x3veQMHi)U8Dcpj8{QL%!hx3K!mmblrm+2oH4@%RX!s*lJuHuT2q5s-;q&5a-tz^uWF@NS79;lZ;Wo=@S~(=A~MB}qQNhDO0Nc*G~M)p)$DRL}@UKD&BA7ba+__*@{D>8EpVn!~w?JfD8zC4`_ji$$EXf@Jy$g6~V+aMqy(SiZ~vd@l|VWh(&Kg`uJ(g3qWt7)S@u9HJ8gwbYU8?<HU;|5+CP3hLap46+0Q7VlmZCL-*4jHa=*J0Hb${}vjXJ26M?@G|LWR<n%(K~H@>r7IsG!NKkEvP+wR+#!mq?lss($~=q`CFaFe*0nMK3B{e;svBtVIb|QuZ@Zv6#QvhHJ}Ej~3V*~UckX7g>0%&yQ{)9Ty1w9YsP0WRm%TPHM|uh%Cl1c;pkRmAwbRGT3mCjP|5d;p8CUmT$mitD)f7F2(MMJf@%IZsknQww(cI7S_2SfmE}&w(W41G9_7L0%-5ACm7wnGbI}r!HI5^(02IY~}oVHPV9Mm}vZwCHiPp`m7P+nr<^`h!ie}O@a%|;9ceI7=I5?J|Lr+0h9HXC{Y1RR?=00dxye=A=jh#K&glp#wKKqumbQk>t{rX{<z=?S@P05;r$U!>)-N}X6n<_|4k{gJ^Ou<HEE4~G4BBP_iy0ujet`x1_M({E*WanY#HAG!h!3<@J1vUs81^rbU@=!sui{3~<-EnqNzVCx08Ms|NNpj^kMM%wmx+&LkDfqhjY8s`l}W9YemHqWOyU9$1fO#vQY@&JHyqO0J|1r;WpBTdr*Hw;U~CP*|iPv>(aej8>PZ{aL=k}6Mpw&zvP@EUPd1fy;ZO5Q|kZmNI`WL`o$1=tOA>kZ#x*3bcxD>?FPcTk}W*w@l*j1I1m1;QGcFme2CqpJ_=L;}h80Yk;WTYDq%LusVaFXDp%5d<&Tw@4+6XQ^QoSkS<7qKvIVtb_N>(!i`|cb3>sjqM75fs5dkL|@Bj34B&{=rT`oBMaP$Gz%<|1r-_n1v-Rsh>nT;s3%}cQ?s6*lOMq@PG>>u;7)VZg~|2cb~Hv@gqK~w0#5#Ed3N-A>hzmfZ>bOYg02$39zJfaFVlGQOD6e^UE!y_ydGT9{{cK`d))
```

</details>

**09:03:15.762** · Activity

- Preparing next builder
- Redesigning universal script
- Training lag teachers

**09:03:39.803** · Activity

- Refining temporal feature representation
- Refining adaptive projections

**09:03:57.733** · Activity

- Computing lag2 group tables
- Designing lag feature encoding

**09:04:19.484** · Activity

- Computing lag-bias features
- Computing attention-lag weights
- Checking bfloat16 precision

**09:04:19.495** · Message from [supervised](Collaborators/supervised.md)

**09:04:19.496** · Message from [targets](Collaborators/targets.md)

**09:04:53.891** · Activity

- Designing lexical cache retrieval
- Planning cache head allocation
- Exploring cache subspaces

**09:04:53.901** · Message from [supervised](Collaborators/supervised.md)

**09:05:29.625** · Activity

- Checking nullspace feasibility
- Designing selective copy heads
- Reducing copy-head noise

**09:05:29.633** · Message from [context](Collaborators/context.md)

**09:05:29.634** · Message from [targets](Collaborators/targets.md)

**09:05:29.635** · Message from [context](Collaborators/context.md)

**09:06:05.906** · Activity

- Deriving corpus-count map
- Modeling repetition saturation
- Designing anchor novelty head

**09:06:05.916** · Message from [targets](Collaborators/targets.md)

**09:06:05.918** · Message from [context](Collaborators/context.md)

**09:06:41.963** · Activity

- Comparing cache calibration options
- Fitting count-based slopes
- Capping count-slope outliers

**09:06:41.974** · Message from [context](Collaborators/context.md)

**09:06:41.975** · Message from [targets](Collaborators/targets.md)

**09:07:15.668** · Activity

- Fitting class-scaled V lookup
- Preparing compact builder code
- Outlining round4 architecture

**09:07:15.678** · Message from [supervised](Collaborators/supervised.md)

**09:07:15.679** · Message from [targets](Collaborators/targets.md)

**09:07:49.402** · Activity

- Clustering standardized predictions
- Computing lag teachers

**09:07:49.412** · Message from [supervised](Collaborators/supervised.md)

**09:08:21.369** · Activity

- Testing lag-mixture estimates
- Building reduced lag features

**09:08:21.378** · Message from [targets](Collaborators/targets.md)

**09:08:51.964** · Activity

- Preparing bilinear directions
- Preparing R3 source reconstruction

**09:08:51.974** · Received [targets · reply 2](Collaborators/targets.md#reply-2)

<details>
<summary>09:09:00.211 · Call 023 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 3
}
```

`code`

```python
import base64,zlib
s=open('/work/builder.py').read(); chunks=[s[:s.index('H=teacher(C);')],s[s.index('# Topic sufficient'):s.index("q='blocks.2.';")]]
for x in chunks:print(len(x),base64.b64encode(zlib.compress(x.encode(),9)).decode())
```

</details>

<details>
<summary>09:09:00.580 · Return 023 · run_python · Completed</summary>

```text
Wall time: 0.3630 seconds
Output:
```

```text
2466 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
```

</details>

**09:09:25.474** · Activity

- Rewriting the teacher function
- Implementing round-four target

<details>
<summary>09:11:04.566 · Call 024 · submit_weights · Round 04</summary>

```json
{
  "request_id": "lag04",
  "reason": "Use causal recency heads and a class-smoothed trigram table. Fit a bilinear lag/current correction to that table with supervised GELU features, while retaining the bigram and topic readouts."
}
```

`source`

```python
import numpy as np, scipy.sparse as sp
from inference import zero_body,save_body
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rng=np.random.default_rng(314);E=np.load('/data/wte.npy');P=np.load('/data/wpe.npy');t=np.load('/train/tokens.npy',mmap_mode='r');V=len(E);d=768;I=np.eye(d); B=zero_body(); cl=np.array([766,767]);slot=np.arange(180);ts=np.arange(240,400);ls=np.arange(505,601); ns=len(slot);nt=len(ts);nl=len(ls);scale=1024*(2/d)**.5
C=sp.csr_matrix((V,V),dtype='f')
for i in range(0,len(t)-1,4000000):
 a=t[i:min(i+4000000,len(t)-1)]; C+=sp.coo_matrix((np.ones(len(a),'f'),(a,t[i+1:i+1+len(a)])),shape=(V,V)).tocsr()
n=np.asarray(C.sum(1))[:,0].astype(float); f=np.asarray(C.sum(0))[0].astype(float);p=(f+1)/(f+1).sum();wi=n/n.sum();order=np.argsort(-f); w=p**.65; w=.5*w/w.sum()+.32*p+.18/V; mu=w@E; X=np.column_stack((E-mu,np.ones(V)));G=X.T@(w[:,None]*X)+np.diag(np.r_[np.full(d,.00008),1e-9]);D=X@np.linalg.inv(G);coef=(w[:,None]*D).astype('f');y=np.log(p);base=y@coef;root=np.linalg.cholesky(G[:d,:d]);A=E-E.mean(0);A/=np.linalg.norm(A,axis=1)[:,None]+1e-8;ai=rng.choice(order[180:],512,replace=False,p=(lambda x:x/x.sum())(p[order[180:]]**.55)); groups=np.argmax(A@A[ai].T,axis=1);groups[order[:180]]=512+np.arange(180);K=692;Gs=sp.csr_matrix((np.ones(V,'f'),(np.arange(V),groups)),shape=(V,K));pg=np.bincount(groups,weights=p,minlength=K)+1e-14;gc=Gs.T@coef
def teacher(C,frac=.04,leafscale=.1,strength=.65,ref=None):
 C=C.tocsr();C.sort_indices();N=np.asarray(C.sum(1)).ravel().astype(float);cg=(C@Gs).toarray();alpha=10+frac*N;bb=3+leafscale*cg;r=(p[None,:] if ref is None else ref);ri=np.arange(len(N))%len(r);pg0=np.asarray(Gs.T@r.T).T+1e-15;lg=(np.log1p(cg/(alpha[:,None]*pg0[ri]))-np.log1p(cg/bb)).astype('f');b0=base if ref is None else base*0;H=lg@gc+b0;J=np.zeros((len(N),24),'i');val=np.zeros(J.shape,'f');L=C.copy()
 for i in range(len(N)):
  sl=slice(C.indptr[i],C.indptr[i+1]);j=C.indices[sl];c=C.data[sl];g=groups[j];L.data[sl]=np.log1p(c*pg0[ri[i],g]/(bb[i,g]*r[ri[i],j]));k=min(len(c),J.shape[1]);
  if k:
   s=np.argpartition(c,-k)[-k:];J[i,:k]=j[s];val[i,:k]=c[s]
 H+=L@coef
 for i in range(0,len(H),128):
  sl=slice(i,i+128);j=J[sl];xx=X[j];dd=D[j];u=xx@dd.transpose(0,2,1);ii=np.arange(j.shape[1]);ci=val[sl];u[:,ii,ii]+=(N[sl,None]+15)/(strength*ci+1e-9);g=groups[j];rr=ri[sl,None];yt=np.take_along_axis(lg[sl],g,1)+np.log1p(ci*pg0[rr,g]/(np.take_along_axis(bb[sl],g,1)*r[rr,j]));yt=yt+y[j] if ref is None else yt;res=yt-(xx@H[sl,:,None])[:,:,0];H[sl]+=(dd.transpose(0,2,1)@np.linalg.solve(u,res[:,:,None]))[:,:,0]
 return H[:,:768]-b0[:768]
H=teacher(C);hm=wi@H;H-=hm;prior=(base[:768]+hm)*.80;HH=(H@root).astype('f');eig,vec=np.linalg.eigh(HH.T@(wi[:,None]*HH));vec=vec[:,-ns:][:,::-1];Z=HH@vec;dec=np.linalg.solve(root.T,vec).T;zs=np.maximum(np.sqrt(wi@(Z**2)),.06);Z/=zs;dec*=zs[:,None];dec*=1.15
P0=P-P.mean(0); Ec=E.astype(float); em=wi@Ec; pcs=np.linalg.svd(P,full_matrices=False)[2][:40]; offset=-P.mean(0); offset[cl]=[1024,-1024]; B['blocks.0.attn_out.bias']=offset; allix=np.arange(d)
def clean(ix):
 u=np.column_stack((pcs[:,ix].T,np.ones(len(ix))));pp=np.zeros((d,len(ix)));pp[ix]=np.eye(len(ix))-u@np.linalg.pinv(u);return pp
def gel(z):return z*.5*(1+np.tanh(.79788456*(z+.044715*z**3)))
def invroot(m):
 e,u=np.linalg.eigh(m);return (u/np.maximum(e,1e-12)**.5)@u.T
def ridge(A,Y,pw,lam):
 M=pw@A;F=(A-M).astype('f');s=np.maximum(np.sqrt(pw@(F**2)),.03);F/=s;ym=pw@Y; R=np.linalg.solve(F.T@(pw[:,None]*F)+lam*np.eye(F.shape[1]),F.T@(pw[:,None]*(Y-ym)))/s[:,None];return R,ym-M@R
left=np.setdiff1d(allix,np.r_[slot,cl,ls]);free=np.setdiff1d(left,ts);Pfree=clean(free);N=np.zeros((d,ns));N[slot]=np.eye(ns);U=np.vstack((P0,8*np.ones(d)));N[free]=-np.linalg.solve(U[:,free].T@U[:,free]+.05*np.eye(len(free)),U[:,free].T@U[:,slot]); gain=1.3;Zt=Z-(Ec+offset)@N/gain;F=[]
for l in range(2):
 ix=np.setdiff1d(allix,cl) if l==0 else left; pr=clean(ix); ee=(Ec-em)@pr; wh=invroot(ee.T@(wi[:,None]*ee)+.0005*np.eye(len(ix))); ex=ee@wh;A0=pr@wh;ids=order[:370] if l==0 else order[370:850]; W=(A0@ex[ids].T)*11/(np.sum(ex[ids]**2,axis=1)+1e-8); bias=np.full(len(ids),-6.6);U,sv,_=np.linalg.svd(ex.T@(wi[:,None]*HH),full_matrices=False);k=100 if l==0 else 30;W=np.column_stack((W,A0@U[:,:k]));bias=np.r_[bias,np.full(k,6.)];rem=d-len(bias); ii=rng.choice(160,rem);W=np.column_stack((W,A0@U[:,ii]*rng.choice([-2.,2.],rem)));bias=np.r_[bias,np.full(rem,-.85)];F.append(gel((Ec-em)@W+bias).astype('f'));q='blocks.%d.'%l;B[q+'ln2.weight'][:]=scale;B[q+'mlp_in.weight']=W.T;B[q+'mlp_in.bias']=bias-(em+offset)@W
F.append(((Ec-em)@Pfree).astype('f'));R,bias=ridge(np.column_stack(F),Zt,wi,.0014);x1=(Ec+offset+P.mean(0)).copy();x2=x1.copy()
for l in range(2):
 q='blocks.%d.'%l;B[q+'mlp_out.weight'][slot]=gain*R[l*d:(l+1)*d].T;x2[:,slot]+=F[l]@B[q+'mlp_out.weight'][slot].T
 if l==0:x1=x2.copy()
N[free]+=gain*(Pfree@R[1536:])[free];readbias=bias-(em+offset)@Pfree@R[1536:];del F,HH
# Long prefix descriptor, predictive topic-word table, and analytic neural readout.
pr=clean(left);ew=(Ec-em)@pr;wh=invroot(ew.T@(wi[:,None]*ew)+.001*np.eye(len(left)));_,u0=np.linalg.eigh(ew.T@(wi[:,None]*ew));pp=pr@wh@u0[:,-320:];et=((Ec-em)@pp).astype('f');bs=64;step=2048;blocks=t[:len(t)//step*step].reshape(-1,step)[:,:1024].reshape(-1,bs);nb=len(blocks);ix0=np.tile(np.arange(16),nb//16)>=8;YY=sp.csr_matrix((np.ones(nb*bs,'f'),blocks.reshape(-1).astype('i'),np.arange(0,(nb+1)*bs,bs,dtype='i')),shape=(nb,V));YY.sum_duplicates();bm=(YY@et).reshape(-1,16,320)/bs;prefix=bm.cumsum(1)[:,:15,:]/np.arange(1,16,dtype='f')[None,:,None];ctx=prefix[:,7:,:].reshape(-1,320).copy();Yb=YY[ix0];del bm,YY,prefix;cm=ctx.mean(0);ctx-=cm;ev,u=np.linalg.eigh(ctx.T@ctx/len(ctx));L=u[:,-nt:]/np.sqrt(ev[-nt:]+.00015);T=(ctx@L).astype('f');Tmat=pp@L;toff=-(em+offset)@Tmat-cm@L;Ktop=3072;A=T[:,-80:].copy()*np.maximum(ev[-80:],1e-8)**.27;A/=np.sqrt((A**2).sum(1,keepdims=True)+1e-8);cent=A[rng.choice(len(T),Ktop,replace=False)];lab=np.concatenate([(A[k:k+2048]@cent.T).argmax(1) for k in range(0,len(T),2048)]);lc=np.bincount(lab,minlength=Ktop).astype(float);pool=sp.csr_matrix((np.ones(len(T),'f'),(lab,np.arange(len(T)))),shape=(Ktop,len(T)));hb=teacher((pool@Yb).tocsr(),.09,.18,.45);del Yb,A;pw=lc/lc.sum();ct=(pool@T)/np.maximum(lc[:,None],1);U,_,_=np.linalg.svd(ct.T@(pw[:,None]*(hb@root)),full_matrices=False);kk=120;dirs=U[:,rng.choice(75,kk)]*rng.choice([-1.,1.],kk);Wt=np.column_stack((np.eye(nt),dirs*1.3));bt=np.r_[np.full(nt,7.),np.full(kk,-.7)];ntf=len(bt);TF=np.zeros((Ktop,ntf));
for k in range(0,len(T),4096):
 z=gel(T[k:k+4096]@Wt+bt).astype('f');TF+=pool[:,k:k+len(z)]@z
TF/=np.maximum(lc[:,None],1);Rt,tbias=ridge(TF,hb,pw,.022);tg=1.07
# Positional skew score: estimate signed lag with exact token-covariance regularization. Suppress the diagonal using token identity.
ix=np.setdiff1d(allix,np.r_[slot,cl]);e=Ec[:,ix].copy();me=e.mean(0);e-=me;e-=e.mean(1,keepdims=True);po=P0[:1023,ix].astype(float);po-=po.mean(1,keepdims=True);dw,v=np.linalg.eigh(e.T@e/V+3e-7*np.eye(len(ix)));B0=v/np.sqrt(dw);u,s,vh=np.linalg.svd(po@B0,full_matrices=False);k=23;R=B0@vh[:k].T;R-=R.mean(0);z=po@R;sd=np.sqrt((z*z).mean(0));R/=sd;z=np.column_stack((z/sd,np.ones(len(z))));cv=np.diag(np.r_[1/sd**2,0]);i,j=np.triu_indices(k+1,1);gg=np.zeros((len(i),len(i)));h=np.zeros(len(i));ij=i*(k+1)+j;ji=j*(k+1)+i
for lag in np.unique(np.r_[1,2,3,4,np.arange(5,47,3),np.arange(48,1023,12)]):
 lo=max(0,488-lag);a=z[lo+lag:];b=z[lo:-lag];yy=a[:,i]*b[:,j]-a[:,j]*b[:,i];goal=32*np.tanh(lag/32)+.1*lag;wt=1/goal**2;ss=a.T@a+b.T@b+len(a)*cv;reg=np.kron(ss,cv)+np.kron(cv,ss);gg+=wt*(yy.T@yy+reg[ij[:,None],ij]-reg[ij[:,None],ji]);h-=wt*goal*yy.sum(0)
M=np.zeros_like(cv);M[i,j]=np.linalg.solve(gg+1e-6*np.eye(len(gg)),h);M-=M.T.copy();u,s,v=np.linalg.svd(M);ff=u*np.sqrt(s*8);fg=v.T*np.sqrt(s*8);AQ=np.zeros((d,64));AK=AQ.copy();AQ[ix,:24]=R@ff[:-1];AK[ix,:24]=R@fg[:-1];rp=rng.normal(size=(len(ix),40));vp=np.linalg.svd(po,full_matrices=False)[2][:30];rp-=vp.T@(vp@rp);rp-=rp.mean(0);aa=e@rp;dw,v=np.linalg.eigh(aa.T@aa/V);rp=(rp@v)*np.sqrt(72/(40*dw));AQ[ix,24:]=rp;AK[ix,24:]=-rp;bq=np.r_[ff[-1],np.zeros(40)]-me@AQ[ix];bk=np.r_[fg[-1],np.zeros(40)]-me@AK[ix]
# Learn lower-dimensional descriptions of predecessors from lag-two outcome counts.
SG=sp.csr_matrix((V,K),dtype='f');
for k in range(0,len(t)-2,3000000):
 a=t[k:min(k+3000000,len(t)-2)];j=groups[t[k+2:k+2+len(a)]];SG+=sp.coo_matrix((np.ones(len(a),'f'),(a,j)),shape=SG.shape).tocsr()
spred=np.sqrt((SG.toarray()+50*pg)/(n[:,None]+50));ixv=np.setdiff1d(allix,cl);pv=clean(ixv);mx=wi@x1;ee=(x1-mx)@pv;wr=invroot(ee.T@(wi[:,None]*ee)+.0008*np.eye(len(ixv)));ex=ee@wr;UU,_,_=np.linalg.svd(ex.T@(wi[:,None]*spred),full_matrices=False);Av=pv@wr@UU[:,:nl];bv=-mx@Av;vt=(x1@Av+bv).astype('f');q='blocks.1.';B[q+'ln1.weight'][:]=scale
for hd in range((nl+63)//64):
 sl=slice(hd*64,(hd+1)*64);kl=slice(d+hd*64,d+(hd+1)*64);B[q+'qkv.weight'][sl]=AQ.T;B[q+'qkv.bias'][sl]=bq;B[q+'qkv.weight'][kl]=AK.T;B[q+'qkv.bias'][kl]=bk
B[q+'qkv.weight'][2*d:2*d+nl]=Av.T;B[q+'qkv.bias'][2*d:2*d+nl]=bv;lgain=3.;B[q+'attn_out.weight'][ls,:nl]=lgain*np.eye(nl)
# Class-smoothed trigram table conditioned on predecessor and current class. Singleton classes preserve common function words.
def partition(U,nanchor,nsolo):
 U=U.copy();U/=np.linalg.norm(U,axis=1)[:,None]+1e-9;a=rng.choice(order[nsolo:],nanchor,replace=False,p=(lambda x:x/x.sum())(wi[order[nsolo:]]**.65));g=np.argmax(U@U[a].T,axis=1);g[order[:nsolo]]=nanchor+np.arange(nsolo);return g
cc=partition(Z[:,:48]*np.sqrt(zs[:48]),160,56);pc=partition(vt[:,:64]*np.exp(-np.arange(64)/75.),192,56);nc=int(cc.max()+1);npre=int(pc.max()+1);cp=sp.csr_matrix((nc*npre,V),dtype='f');
for k in range(0,len(t)-2,3500000):
 a=t[k:min(k+3500000,len(t)-2)];ci=pc[a]*nc+cc[t[k+1:k+len(a)+1]];cp+=sp.coo_matrix((np.ones(len(a),'f'),(ci,t[k+2:k+len(a)+2])),shape=cp.shape).tocsr()
basec=(sp.csr_matrix((np.ones(V,'f'),(cc,np.arange(V))),shape=(nc,V))@C).toarray();nf=basec.sum(1,keepdims=True);rprior=(basec+(35+.003*nf)*p)/(nf*1.003+35);dh=teacher(cp,.09,.17,.62,rprior);fq=np.ravel(cp.sum(1)).astype(float);fq/=fq.sum();dh-=fq@dh;zz=(dh@root).astype('f');ev,uv=np.linalg.eigh(zz.T@(fq[:,None]*zz));uv=uv[:,-150:][:,::-1];dz=(zz@uv).astype('f');ddec=np.linalg.solve(root.T,uv).T
# Estimate the local feature moments, including the positional mixture, on a fixed sparse sample of training positions.
cu=36;cur=((x2@N/gain+readbias)[:,:cu]).astype('f');sel=np.arange(1037,len(t)-2,263);ids=t[sel];offs=np.arange(32);Pq=(P0@AQ).astype('f');Pk=(P0@AK).astype('f');eq=(Ec@AQ+bq).astype('f');ek=(Ec@AK+bk).astype('f');AL=np.zeros((len(ids),nl),'f');
def bf(x):
 x=np.ascontiguousarray(x,dtype='f');i=x.view('uint32');return ((i+32767+((i>>16)&1))&np.uint32(0xffff0000)).view('f')
for k in range(0,len(sel),1024):
 si=sel[k:k+1024];pos=si%512+512;j=t[si[:,None]-offs];qq=bf(eq[t[si]]+Pq[pos]);ke=bf(ek[j]+Pk[pos[:,None]-offs]);score=np.einsum('bh,bth->bt',qq,ke)/8;score=np.exp(score-score.max(1,keepdims=True));al=score/score.sum(1,keepdims=True);AL[k:k+len(si)]=np.einsum('bt,bth->bh',al,vt[j])+(x2[t[si]][:,ls]+P0[pos][:,ls])/lgain
C0=cur[ids];muC=C0.mean(0);muL=AL.mean(0);C0-=muC;AL-=muL;wc=invroot(C0.T@C0/len(ids)+.035*np.eye(cu));wl=invroot(AL.T@AL/len(ids)+.055*np.eye(nl));C0=(C0@wc).astype('f');AL=(AL@wl).astype('f');tar=(dz[pc[t[sel-1]]*nc+cc[ids]]+.31*dz[pc[t[sel-2]]*nc+cc[ids]]+.15*dz[pc[t[sel-3]]*nc+cc[ids]]).astype('f');nf0=ns+ntf;rem=d-nf0;npair=(rem-nl)//2;Cw=np.zeros((cu,rem));Lw=np.zeros((nl,rem));Lb=np.zeros(rem);Lw[:,:nl]=np.eye(nl);Lb[:nl]=6.;sub=np.arange(0,len(ids),3);aa=AL[sub];bb=C0[sub];di=nl
for k in range((npair+1)//2):
 v,u,uh=None,None,None;v,s,uh=np.linalg.svd(bb.T@(aa*tar[sub,k,None]),full_matrices=False)
 for z in range(2):
  if di+1>=rem:break
  Cw[:,di:di+2]=v[:,z,None];Lw[:,di:di+2]=uh[z,:,None]*np.array([[1.,-1.]]);di+=2
fl=gel(C0@Cw+AL@Lw+Lb).astype('f');rl,bl=ridge(fl,tar,np.full(len(tar),1/len(tar)),.014);rl=rl@ddec;bl=bl@ddec;Wl=(N[:,:cu]/gain)@wc@Cw;Wl[ls]+=(wl@Lw)/lgain;lb=(readbias[:cu]-muC)@wc@Cw-muL@wl@Lw+Lb;dg=1.0
q='blocks.2.';B[q+'ln1.weight'][:]=scale; B[q+'qkv.weight'][1536:1536+nt]=Tmat.T; B[q+'qkv.bias'][1536:1536+nt]=toff;B[q+'attn_out.weight'][ts,:nt]=4*np.eye(nt);B[q+'ln2.weight'][:]=scale;B[q+'mlp_in.weight'][:ns]=N.T/gain;B[q+'mlp_in.bias'][:ns]=6+readbias;B[q+'mlp_in.weight'][ns:nf0,ts]=Wt.T/4;B[q+'mlp_in.bias'][ns:nf0]=bt;B[q+'mlp_in.weight'][nf0:]=Wl.T;B[q+'mlp_in.bias'][nf0:]=lb;read=np.vstack((dec,Rt*tg,rl*dg));oc=-6*dec.sum(0)+tbias*tg+bl*dg
fin=18.;read[:,cl]=0;read-=read.mean(1,keepdims=True);oc[cl]=0;oc-=oc.mean();B[q+'mlp_out.weight']=fin*read.T;B[q+'mlp_out.bias']=fin*oc;B[q+'mlp_out.bias'][cl]=[32768,-32768];B['ln_f.weight'][:]=32768*(2/d)**.5/fin;B['ln_f.weight'][cl]=0;B['ln_f.bias']=prior;save_body(B,'body.f32')
```

</details>

<details>
<summary>09:15:25.074 · Return 024 · submit_weights · Completed</summary>

```text
Wall time: 260.4946 seconds
Output:
```

```text
{"request_id":"lag04","round":4,"remaining":46,"training_unlocked_round":1,"status":"running"}
```

</details>

**09:15:25.076** · Message from [supervised](Collaborators/supervised.md)

**09:15:25.077** · Message from [supervised](Collaborators/supervised.md)

**09:15:25.078** · Message from [context](Collaborators/context.md)

**09:15:25.079** · Received [context · reply 2](Collaborators/context.md#reply-2)

**09:15:52.561** · Activity

- Building round-five cache
- Checking R4 lag weights

<details>
<summary>09:15:52.600 · Call 025 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "lag04"
}
```

</details>

<details>
<summary>09:25:07.822 · Return 025 · run_python · Completed</summary>

```text
Wall time: 555.2108 seconds
Output:
```

```text
{"request_id":"lag04","round":4,"remaining":46,"training_unlocked_round":1,"status":"completed","ppl":305.53564629631984}
```

</details>

**09:25:07.825** · Received [supervised · reply 2](Collaborators/supervised.md#reply-2)

**09:25:34.329** · Activity

- Planning lag-capture induction heads
- Measuring hidden signals

<details>
<summary>09:25:35.077 · Call 026 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 4
}
```

`code`

```python
import torch, numpy as np
from inference import Decoder
from diagnostics import trace_hidden
m=Decoder('/work/body.f32','/data','cpu',torch.float32);torch.set_num_threads(4);t=np.load('/train/tokens.npy',mmap_mode='r');rr=np.random.default_rng(5);out=[];dl=[]
for a in rr.integers(0,len(t)-1024,32):
 ids=torch.tensor(t[a:a+1024].astype('i8'));H,s=trace_hidden(m,ids[None,:]); s2=s['blocks.1.q'][0,0]@s['blocks.1.k'][0,0].T/8; s2=s2.masked_fill(torch.ones_like(s2,dtype=torch.bool).triu(1),-1e9).softmax(-1);ii=torch.arange(512,1023);dl.append(torch.stack([s2[ii,ii-i] for i in range(12)],1).mean(0).numpy());x=s['blocks.2.gelu'][0,ii];ww=m.params['blocks.2.mlp_out.weight'].T/18;delta=[(x[:,a:b]-x[:,a:b].mean(0))@ww[a:b] for a,b in [(0,180),(180,460),(460,768)]];df=[m.params['ln_f.bias'][None,:].expand(len(ii),-1),*delta];log=H[0,ii]@m.wte.T;prob=log.softmax(-1);mean=prob@m.wte;D=(mean-m.wte[ids[ii+1]]);out.append(torch.stack([(v*D).sum(-1) for v in df],1).numpy());
print(np.mean(dl,0),np.concatenate(out).mean(0));b=m.params['blocks.2.mlp_in.weight'].numpy();cl=np.array([766,767]);print('mlp rank', np.linalg.matrix_rank(b),np.linalg.svd(b,compute_uv=False)[::64]); print(np.max(abs(m.params['blocks.1.qkv.weight'].numpy()),axis=1)[:24])
```

</details>

**09:25:35.078** · Follow-up to [supervised](Collaborators/supervised.md)

<details>
<summary>09:25:35.080 · Call 027 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 4
}
```

`code`

```python
import zlib,base64
s=open('/work/builder.py','rb').read();print(len(s));print(base64.b64encode(zlib.compress(s,9)).decode())
```

</details>

<details>
<summary>09:25:46.363 · Return 026 · run_python · Completed</summary>

```text
Wall time: 11.2786 seconds
Output:
```

```text
[0.02272608 0.37727144 0.24218751 0.14714992 0.08835348 0.05210384
 0.03031625 0.01800115 0.00987193 0.00551818 0.00306372 0.00162743] [0.37664264 0.33591354 0.0187847  0.09561678]
mlp rank 436 [1.1220089e+01 1.8976861e+00 1.1624274e+00 8.2559901e-01 5.0541818e-01
 4.1003048e-01 2.5000000e-01 6.3789180e-08 2.6142219e-08 3.0770801e-16
 1.3162957e-16 4.1009236e-17]
[ 5.646852   4.6810513  7.1230927 11.68127   33.634453  21.329254
 23.95865   13.163272  18.893782  13.03641   12.92912   15.032318
 13.920713   5.319736  15.313868   2.5496197  2.7572687  1.8881986
  4.6457725  6.8735776  1.5892501  3.282528   2.7370026  1.3828167]
```

</details>

<details>
<summary>09:25:46.758 · Return 027 · run_python · Completed</summary>

```text
Wall time: 0.3884 seconds
Output:
```

```text
12813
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
```

</details>

**09:26:20.808** · Activity

- Preparing registered-logit calibration
- Preparing fixed-sample marginals
- Planning final calibration

**09:26:42.310** · Activity

- Computing attention calibration features
- Defining conditional cache targets
- Implementing R4 kernel cache

**09:27:06.318** · Activity

- Preparing position-0 sentinel
- Designing t−1 forwarding clock
- Adding positional hinges

**09:27:28.113** · Activity

- Comparing position signals
- Designing localized position codes
- Designing PCA bump codes

**09:27:28.122** · Message from [supervised](Collaborators/supervised.md)

**09:28:01.152** · Activity

- Deriving RBF-to-WPE regression
- Evaluating sawtooth clock
- Normalizing head scores

**09:28:17.355** · Activity

- Estimating token-dependent noise
- Exploring sentinel anchors
- Constructing WPE indicators

**09:28:39.634** · Activity

- Smoothing positional signals
- Designing periodic prefix encodings
- Choosing oscillatory clock features

**09:28:54.896** · Activity

- Setting up random-walk retrieval
- Building prefix sign hashes
- Testing phase-code slopes

**09:28:54.905** · Message from [supervised](Collaborators/supervised.md)

**09:29:29.480** · Activity

- Evaluating attention approximations
- Training cache readout
- Estimating Fisher readout

**09:29:52.119** · Activity

- Preparing least-squares calibration
- Implementing q/k and V/O
- Fitting clean-left AQ mapping

**09:30:05.821** · Activity

- Fitting wtime from Xraw
- Fitting x2 key model

**09:30:24.169** · Activity

- Calibrating token rarity weights
- Damping cache amplitudes

**09:30:48.230** · Activity

- Computing conditional recurrence counts
- Fitting normalized source codes
- Normalizing Q, scaling K

**09:31:02.950** · Activity

- Checking token norm variability
- Building CCA key features

**09:31:26.324** · Activity

- Estimating conditional feature means
- Constructing retrieval features

**09:31:26.331** · Message from [supervised](Collaborators/supervised.md)

**09:31:58.624** · Activity

- Preparing calibration cache
- Calibrating R4 priors
- Building labeled output branch

**09:32:20.738** · Activity

- Preparing weighted ridge fit
- Testing position carrier

**09:32:43.089** · Activity

- Fitting predictive recency
- Building Kextra map

**09:33:02.732** · Activity

- Fitting rare-specific V scale
- Computing token-repeat statistics

### 09:33:02.815 · Progress

The gateway recovered. The topic model scored **322.60**, and adding nearby-token context brought it to **305.54**. Diagnostics show the model still assigns too little probability to content words that recur in the same passage, so I’ll test a retrieval branch aimed at that error.

<details>
<summary>09:34:40.984 · Call 028 · submit_weights · Round 05</summary>

```json
{
  "request_id": "cache05",
  "reason": "Use spare final attention heads for a recency-weighted lexical cache and approximate induction. Constrain their write directions to preserve existing MLP predictions and calibrate the prior from the registered parent."
}
```

`source`

```python
# Reproduce the complete registered round-4 construction (zlib-compressed Python source).
import base64,zlib
exec(zlib.decompress(base64.b64decode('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'.replace('8S9/appc','8S9wc'))))
# One-shot prior calibration from mean conditional probabilities of registered parent.
import torch
from inference import Decoder
torch.set_num_threads(4);model=Decoder('body.f32','/data','cpu',torch.float32);qm=np.zeros(V);rng5=np.random.default_rng(168);samples=rng5.integers(0,(len(t)-1024)//512,112)*512
with torch.inference_mode():
 for a in samples:
  it=torch.from_numpy(t[a:a+1024].astype('i8'))[None,:];hh=model.hidden(it)[0,511:1023:3];qm+=torch.softmax(hh@model.wte.T,dim=-1).sum(0).numpy()
qm/=qm.sum();wcal=(.7*np.sqrt(qm*p)+.3*p);wcal/=wcal.sum();XX=Ec-wcal@Ec;delta=np.linalg.solve(XX.T@(wcal[:,None]*XX)+.00015*I,XX.T@(wcal*np.clip(np.log((p+1e-9)/(qm+1e-9)),-6,4)));B['ln_f.bias']+=.75*delta
# Token lookup by a fixed ridge map of the available residual coordinates.
ix=np.setdiff1d(allix,np.r_[cl,ls]);pt=clean(ix);wx=.55*p+.45*p**.55/(p**.55).sum();ms=wx@x2;ee=(x2-ms)@pt;Fwd=pt@np.linalg.solve(ee.T@(wx[:,None]*ee)+.0002*np.eye(len(ix)),ee.T*wx)
def lookup(Y):
 W=Fwd@Y;return W,wx@Y-ms@W
q='blocks.2.';Jm=np.vstack((B[q+'mlp_in.weight'],I[cl],np.ones((1,d))));_,sv,rh=np.linalg.svd(Jm,full_matrices=False);J=rh[sv<1e-5].T;EJ=(Ec-p@Ec)@J;JO=J@invroot(EJ.T@(p[:,None]*EJ)+.0009*np.eye(J.shape[1]));rot,_=np.linalg.qr(rng5.normal(size=(J.shape[1],320)));JO=JO@rot;Yc=(Ec-p@Ec)@JO
# A loose monotone recency key; fit time against positions under additive token covariance.
ii=left;ptm=I[:,ii];ptm-=ptm.sum(1,keepdims=True)/len(ii);ep=(Ec-em)@ptm;po=P0@ptm;Time=ptm@np.linalg.solve(po.T@po+1024*(ep.T@(wi[:,None]*ep))+.001*np.eye(len(ii)),po.T@(np.arange(1024)-512));Rarity,Rb=lookup(np.clip(-.32*np.log(p*5000),-1.7,1.7));
# Induction keys are the directions of the local lag representation most predictive of preceding-token identity.
Yprev=(C.T@vt[:,:36])/(f[:,None]+30);Wprev,Bprev=lookup(Yprev);ALmat=np.zeros((d,nl));ALmat[ls]=wl/lgain;Kmat=np.column_stack((ALmat,Wprev));Kb=np.r_[-muL@wl,Bprev];Xs=np.column_stack((AL,x2[ids]@Wprev+Bprev));mks=Xs.mean(0);Xs-=mks;Ys=vt[t[sel-1]].astype('f');mys=Ys.mean(0);Ys-=mys;ka=invroot(Xs.T@Xs/len(Xs)+.07*np.eye(Xs.shape[1]));qa=invroot(Ys.T@Ys/len(Xs)+.06*np.eye(Ys.shape[1]));uu,sv,vv=np.linalg.svd(ka@(Xs.T@Ys/len(Xs))@qa,full_matrices=False);rd=44;Ik=Kmat@ka@uu[:,:rd];Ibc=(Kb-mks)@ka@uu[:,:rd];Qt=(vt-mys)@qa@vv[:rd].T;Qt*=11/np.maximum((Qt**2).sum(1,keepdims=True),rd*.65);Iq,Ibq=lookup(Qt)
# Token-specific copy amplitudes penalize ubiquitous and locally bursty types.
block=t[:len(t)//512*512].reshape(-1,512)[::4,:128];by=sp.csr_matrix((np.ones(block.size,'f'),block.ravel().astype('i'),np.arange(0,block.size+1,128,dtype='i')),shape=(len(block),V));by.sum_duplicates();nf=np.ravel(by.sum(0));by.data*=by.data-1;burst=(np.ravel(by.sum(0))+8)/(nf+8);ac=43*np.clip((-np.log(p)-3.8)/5,0,1.25)/np.sqrt(1+burst);ccp=C.copy();ccp.data*=np.log((np.repeat(n,np.diff(C.indptr))+10)/(C.data+10*p[C.indices]));ai0=np.clip(.86*np.ravel(ccp.sum(0))/(f+1),.5,9.)
for ind,start,nh in [(0,3,4),(1,7,5)]:
 m=18 if ind else 50; kk,kb=lookup((Ec-wx@Ec)@dec[:m].T);eta=.68 if ind else .47;aq=np.zeros((d,64));ak=aq.copy();qb=np.zeros(64);kb0=qb.copy();aq[:,:m]=N[:,:m]/gain;qb[:m]=readbias[:m];ak[:,:m]=8*eta*kk;kb0[:m]=8*eta*kb
 if ind:
  aq[:,m:m+rd]=Iq;qb[m:m+rd]=Ibq;ak[:,m:m+rd]=8*Ik;kb0[m:m+rd]=8*Ibc
 qb[-1]=1;ak[:,-1]=8*(Time/(285 if ind else 125)+Rarity*(.10 if ind else 1.));kb0[-1]=0;nk=64*nh;val=Yc[:,:nk];amp=ai0 if ind else ac;target=amp[:,None]*val/np.maximum(np.sum(val**2,axis=1,keepdims=True),nk*.23);vv,vb=lookup(target);sl=slice(start*64,(start+nh)*64);B[q+'qkv.weight'][2*d+sl.start:2*d+sl.stop]=vv.T;B[q+'qkv.bias'][2*d+sl.start:2*d+sl.stop]=vb;B[q+'attn_out.weight'][:,sl]=fin*JO[:,:nk];
 for hd in range(start,start+nh):
  a=slice(hd*64,(hd+1)*64);k=slice(d+a.start,d+a.stop);B[q+'qkv.weight'][a]=aq.T;B[q+'qkv.bias'][a]=qb;B[q+'qkv.weight'][k]=ak.T;B[q+'qkv.bias'][k]=kb0
save_body(B,'body.f32')
```

</details>

<details>
<summary>09:39:34.523 · Return 028 · submit_weights · Completed</summary>

```text
Wall time: 293.5279 seconds
Output:
```

```text
{"request_id":"cache05","round":5,"remaining":45,"training_unlocked_round":1,"status":"running"}
```

</details>

**09:39:34.525** · Message from [supervised](Collaborators/supervised.md)

**09:39:34.526** · Message from [supervised](Collaborators/supervised.md)

**09:39:34.527** · Message from [supervised](Collaborators/supervised.md)

**09:39:34.528** · Message from [supervised](Collaborators/supervised.md)

**09:39:34.529** · Received [supervised · reply 3](Collaborators/supervised.md#reply-3)

**09:39:48.058** · Activity

- Evaluating R5 diagnostics

<details>
<summary>09:39:48.102 · Call 029 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "cache05"
}
```

</details>

<details>
<summary>11:13:43.750 · Return 029 · run_python · Failed</summary>

```text
Wall time: 463.7457 seconds
Output:
```

```text
H100 gateway unavailable. Check the operator SSH connection and retry.
```

</details>

**11:14:15.623** · Activity

- Designing neural n-gram model
- Deriving residual token features
- Calculating residual token scores

**11:14:36.845** · Activity

- Exploring R5 amplitude calibration
- Designing gated context features
- Designing skip-two features

**11:14:55.181** · Activity

- Computing the value vector
- Solving the clock vector

**11:15:12.674** · Activity

- Setting up paired clock offsets
- Patching clock coordinates

**11:15:35.323** · Activity

- Checking output-logit projection
- Updating clock clamps
- Adjusting final clamp bias

**11:15:54.853** · Activity

- Evaluating R4 calibration options
- Patching exact R4 build
- Preparing isolated calibration

**11:16:12.651** · Activity

- Implementing geometric filter
- Applying coarse position gate

**11:16:28.178** · Activity

- Refining repeated-token attention
- Implementing R5 clock

<details>
<summary>11:16:28.253 · Call 030 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "cache05"
}
```

</details>

<details>
<summary>11:16:29.233 · Return 030 · run_python · Completed</summary>

```text
Wall time: 0.2234 seconds
Output:
```

```text
{"request_id":"cache05","round":5,"remaining":45,"training_unlocked_round":1,"status":"completed","ppl":264.4487865365364}
```

</details>

**11:16:45.490** · Activity

- Planning speed and time

<details>
<summary>11:16:52.266 · Call 031 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 5
}
```

`code`

```python
import numpy as np,torch
from inference import Decoder
from diagnostics import trace_hidden
m=Decoder('/work/body.f32','/data','cpu',torch.float32);torch.set_num_threads(4);t=np.load('/train/tokens.npy',mmap_mode='r');rng=np.random.default_rng(676);lst=[];stats=[];G=np.zeros((4,4));N=0
for a in rng.integers(0,len(t)-1024,88):
 ids=torch.tensor(t[a:a+1024].astype('i8'));hh,s=trace_hidden(m,ids[None,:]);ii=torch.arange(511,1023,2);yy=ids[ii+1];l=hh[0,ii]@m.wte.T;p=l.softmax(-1);mi=p@m.wte;hd=s['blocks.2.heads'][0,:,ii].transpose(0,1).reshape(len(ii),768);ow=m.params['blocks.2.attn_out.weight'].T/18;comp=[hd[:,192:448]@ow[192:448],hd[:,448:]@ow[448:],m.params['ln_f.bias'][None,:].expand(len(ii),-1),hh[0,ii]-m.params['ln_f.bias']];lst.append(torch.stack([((mi-m.wte[yy])*h).sum(1) for h in comp],1).numpy());logit=[v@m.wte.T for v in comp];vs=[u-(p*u).sum(1,keepdims=True) for u in logit];
 for i,x in enumerate(vs):
  for j,y in enumerate(vs):G[i,j]+=(p*x*y).sum().item()
 N+=len(ii);stats.append([v.max(-1).values.mean().item() for v in logit]);
print(np.concatenate(lst).mean(0),G/N,np.mean(stats,0))
```

</details>

<details>
<summary>11:16:52.272 · Call 032 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 5
}
```

`code`

```python
import zlib,base64
s=open('/work/builder.py').read();s=s[s.index('# One-shot'):];print(s[:300]);print(len(s),base64.b64encode(zlib.compress(s.encode(),9)).decode())
```

</details>

**11:16:52.272** · Follow-up to [supervised](Collaborators/supervised.md)

<details>
<summary>11:18:00.599 · Return 031 · run_python · Completed</summary>

```text
Wall time: 68.3268 seconds
Output:
```

```text
[ 0.23325108  0.09689741 -0.26072145  0.92493415] [[ 5.93796935e-01  8.33826423e-02 -4.86924998e-01  8.49016204e-01]
 [ 8.33826422e-02  1.87210742e-01  9.34869214e-05  4.03274046e-01]
 [-4.86924998e-01  9.34865774e-05  3.43412678e+00  9.63884765e-02]
 [ 8.49016208e-01  4.03274045e-01  9.63884750e-02  4.37153884e+00]] [3.36676825 1.37270839 1.46212375 9.67123852]
```

</details>

<details>
<summary>11:18:00.962 · Return 032 · run_python · Completed</summary>

```text
Wall time: 0.3555 seconds
Output:
```

```text
# One-shot prior calibration from mean conditional probabilities of registered parent.
import torch
from inference import Decoder
torch.set_num_threads(4);model=Decoder('body.f32','/data','cpu',torch.float32);qm=np.zeros(V);rng5=np.random.default_rng(168);samples=rng5.integers(0,(len(t)-1024)//512,1
3872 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
```

</details>

**11:18:21.483** · Activity

- Checking R5 branch diagnostics
- Calculating six component estimators

<details>
<summary>11:18:24.593 · Call 033 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 5
}
```

`code`

```python
import numpy as np,torch
from inference import Decoder
from diagnostics import trace_hidden
m=Decoder('/work/body.f32','/data','cpu',torch.float32);torch.set_num_threads(4);t=np.load('/train/tokens.npy',mmap_mode='r');rng=np.random.default_rng(155);lst=[];G=0;N=0
for a in rng.integers(0,len(t)-1024,96):
 ids=torch.tensor(t[a:a+1024].astype('i8'));hh,s=trace_hidden(m,ids[None,:]);ii=torch.arange(511,1023,6);yy=ids[ii+1];l=hh[0,ii]@m.wte.T;p=l.softmax(-1);mi=p@m.wte;hd=s['blocks.2.heads'][0,:,ii].transpose(0,1).reshape(len(ii),768);ow=m.params['blocks.2.attn_out.weight'].T/18;x=s['blocks.2.gelu'][0,ii];ww=m.params['blocks.2.mlp_out.weight'].T/18;c1=(x[:,:180]-6)@ww[:180];c2=x[:,180:460].clone();c2[:,:160]-=7;c2=c2@ww[180:460];c3=x[:,460:].clone();c3[:,:96]-=6;c3=c3@ww[460:];co=[hd[:,192:448]@ow[192:448],hd[:,448:]@ow[448:],c1,c2,c3,m.params['ln_f.bias'][None,:].expand(len(ii),-1)];co.append(hh[0,ii]-sum(co));lst.append(torch.stack([((mi-m.wte[yy])*h).sum(1) for h in co],1).numpy());lo=torch.stack([v@m.wte.T for v in co],0);vs=lo-(p*lo).sum(-1,keepdims=True);G+=((p*vs).reshape(len(co),-1)@vs.reshape(len(co),-1).T).numpy();N+=len(ii)
print('g',np.concatenate(lst).mean(0));print('v',G/N);
```

</details>

<details>
<summary>11:18:55.171 · Return 033 · run_python · Completed</summary>

```text
Wall time: 30.5758 seconds
Output:
```

```text
g [ 0.22500794  0.09350407  0.38694653  0.1358851   0.06830058 -0.26965436
  0.02815917]
v [[ 5.2275848e-01  8.1194855e-02  2.3387320e-02  3.2002515e-01
   8.6515048e-04 -4.6743178e-01 -1.4530301e-01]
 [ 8.1194855e-02  1.8923886e-01  8.3030149e-02  4.0948443e-02
   1.2356956e-02 -1.6536706e-03 -9.6133845e-03]
 [ 2.3387320e-02  8.3030149e-02  1.6068014e+00 -9.1639578e-02
   2.2319736e-01  2.9573083e-01  6.2404856e-02]
 [ 3.2002515e-01  4.0948443e-02 -9.1639578e-02  6.5800989e-01
  -7.8759221e-03 -3.7960351e-01 -1.4261745e-01]
 [ 8.6515007e-04  1.2356955e-02  2.2319736e-01 -7.8759212e-03
   1.2214935e-01  6.6473544e-02  2.1169029e-02]
 [-4.6743184e-01 -1.6536706e-03  2.9573083e-01 -3.7960351e-01
   6.6473544e-02  3.3739424e+00  5.9679431e-01]
 [-1.4530301e-01 -9.6133845e-03  6.2404864e-02 -1.4261745e-01
   2.1169029e-02  5.9679431e-01  2.7617693e-01]]
```

</details>

**11:19:32.705** · Activity

- Preparing component reweighting
- Preparing hierarchical n-gram teacher
- Encoding three-token context

**11:19:32.714** · Message from [supervised](Collaborators/supervised.md)

**11:20:02.334** · Activity

- Evaluating context binning
- Deriving bigram teachers
- Ranking predictive pairs

**11:20:02.339** · Message from [supervised](Collaborators/supervised.md)

**11:20:37.707** · Activity

- Exploring conditional features.
- Assessing KL on subsets.
- Drafting the dual-build R6.

**11:20:55.065** · Activity

- Recovering R4 pre-activations
- Mapping clock-subspace constraints
- Assessing b2 map orthogonalization

**11:23:19.100** · Context compacted

**11:23:19.103** · Message from [supervised](Collaborators/supervised.md)

**11:23:19.104** · Message from [supervised](Collaborators/supervised.md)

**11:23:19.106** · Message from [supervised](Collaborators/supervised.md)

**11:23:19.107** · Received [supervised · reply 4](Collaborators/supervised.md#reply-4)

**11:23:26.708** · Activity

- Locating actual code

<details>
<summary>11:23:26.735 · Call 034 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 4
}
```

`code`

```python
print(open('/work/builder.py').read())
```

</details>

<details>
<summary>11:23:27.153 · Return 034 · run_python · Completed</summary>

```text
Wall time: 0.4129 seconds
Output:
```

```text
import numpy as np, scipy.sparse as sp
from inference import zero_body,save_body
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rng=np.random.default_rng(314);E=np.load('/data/wte.npy');P=np.load('/data/wpe.npy');t=np.load('/train/tokens.npy',mmap_mode='r');V=len(E);d=768;I=np.eye(d); B=zero_body(); cl=np.array([766,767]);slot=np.arange(180);ts=np.arange(240,400);ls=np.arange(505,601); ns=len(slot);nt=len(ts);nl=len(ls);scale=1024*(2/d)**.5
C=sp.csr_matrix((V,V),dtype='f')
for i in range(0,len(t)-1,4000000):
 a=t[i:min(i+4000000,len(t)-1)]; C+=sp.coo_matrix((np.ones(len(a),'f'),(a,t[i+1:i+1+len(a)])),shape=(V,V)).tocsr()
n=np.asarray(C.sum(1))[:,0].astype(float); f=np.asarray(C.sum(0))[0].astype(float);p=(f+1)/(f+1).sum();wi=n/n.sum();order=np.argsort(-f); w=p**.65; w=.5*w/w.sum()+.32*p+.18/V; mu=w@E; X=np.column_stack((E-mu,np.ones(V)));G=X.T@(w[:,None]*X)+np.diag(np.r_[np.full(d,.00008),1e-9]);D=X@np.linalg.inv(G);coef=(w[:,None]*D).astype('f');y=np.log(p);base=y@coef;root=np.linalg.cholesky(G[:d,:d]);A=E-E.mean(0);A/=np.linalg.norm(A,axis=1)[:,None]+1e-8;ai=rng.choice(order[180:],512,replace=False,p=(lambda x:x/x.sum())(p[order[180:]]**.55)); groups=np.argmax(A@A[ai].T,axis=1);groups[order[:180]]=512+np.arange(180);K=692;Gs=sp.csr_matrix((np.ones(V,'f'),(np.arange(V),groups)),shape=(V,K));pg=np.bincount(groups,weights=p,minlength=K)+1e-14;gc=Gs.T@coef
def teacher(C,frac=.04,leafscale=.1,strength=.65,ref=None):
 C=C.tocsr();C.sort_indices();N=np.asarray(C.sum(1)).ravel().astype(float);cg=(C@Gs).toarray();alpha=10+frac*N;bb=3+leafscale*cg;r=(p[None,:] if ref is None else ref);ri=np.arange(len(N))%len(r);pg0=np.asarray(Gs.T@r.T).T+1e-15;lg=(np.log1p(cg/(alpha[:,None]*pg0[ri]))-np.log1p(cg/bb)).astype('f');b0=base if ref is None else base*0;H=lg@gc+b0;J=np.zeros((len(N),24),'i');val=np.zeros(J.shape,'f');L=C.copy()
 for i in range(len(N)):
  sl=slice(C.indptr[i],C.indptr[i+1]);j=C.indices[sl];c=C.data[sl];g=groups[j];L.data[sl]=np.log1p(c*pg0[ri[i],g]/(bb[i,g]*r[ri[i],j]));k=min(len(c),J.shape[1]);
  if k:
   s=np.argpartition(c,-k)[-k:];J[i,:k]=j[s];val[i,:k]=c[s]
 H+=L@coef
 for i in range(0,len(H),128):
  sl=slice(i,i+128);j=J[sl];xx=X[j];dd=D[j];u=xx@dd.transpose(0,2,1);ii=np.arange(j.shape[1]);ci=val[sl];u[:,ii,ii]+=(N[sl,None]+15)/(strength*ci+1e-9);g=groups[j];rr=ri[sl,None];yt=np.take_along_axis(lg[sl],g,1)+np.log1p(ci*pg0[rr,g]/(np.take_along_axis(bb[sl],g,1)*r[rr,j]));yt=yt+y[j] if ref is None else yt;res=yt-(xx@H[sl,:,None])[:,:,0];H[sl]+=(dd.transpose(0,2,1)@np.linalg.solve(u,res[:,:,None]))[:,:,0]
 return H[:,:768]-b0[:768]
H=teacher(C);hm=wi@H;H-=hm;prior=(base[:768]+hm)*.80;HH=(H@root).astype('f');eig,vec=np.linalg.eigh(HH.T@(wi[:,None]*HH));vec=vec[:,-ns:][:,::-1];Z=HH@vec;dec=np.linalg.solve(root.T,vec).T;zs=np.maximum(np.sqrt(wi@(Z**2)),.06);Z/=zs;dec*=zs[:,None];dec*=1.15
P0=P-P.mean(0); Ec=E.astype(float); em=wi@Ec; pcs=np.linalg.svd(P,full_matrices=False)[2][:40]; offset=-P.mean(0); offset[cl]=[1024,-1024]; B['blocks.0.attn_out.bias']=offset; allix=np.arange(d)
def clean(ix):
 u=np.column_stack((pcs[:,ix].T,np.ones(len(ix))));pp=np.zeros((d,len(ix)));pp[ix]=np.eye(len(ix))-u@np.linalg.pinv(u);return pp
def gel(z):return z*.5*(1+np.tanh(.79788456*(z+.044715*z**3)))
def invroot(m):
 e,u=np.linalg.eigh(m);return (u/np.maximum(e,1e-12)**.5)@u.T
def ridge(A,Y,pw,lam):
 M=pw@A;F=(A-M).astype('f');s=np.maximum(np.sqrt(pw@(F**2)),.03);F/=s;ym=pw@Y; R=np.linalg.solve(F.T@(pw[:,None]*F)+lam*np.eye(F.shape[1]),F.T@(pw[:,None]*(Y-ym)))/s[:,None];return R,ym-M@R
left=np.setdiff1d(allix,np.r_[slot,cl,ls]);free=np.setdiff1d(left,ts);Pfree=clean(free);N=np.zeros((d,ns));N[slot]=np.eye(ns);U=np.vstack((P0,8*np.ones(d)));N[free]=-np.linalg.solve(U[:,free].T@U[:,free]+.05*np.eye(len(free)),U[:,free].T@U[:,slot]); gain=1.3;Zt=Z-(Ec+offset)@N/gain;F=[]
for l in range(2):
 ix=np.setdiff1d(allix,cl) if l==0 else left; pr=clean(ix); ee=(Ec-em)@pr; wh=invroot(ee.T@(wi[:,None]*ee)+.0005*np.eye(len(ix))); ex=ee@wh;A0=pr@wh;ids=order[:370] if l==0 else order[370:850]; W=(A0@ex[ids].T)*11/(np.sum(ex[ids]**2,axis=1)+1e-8); bias=np.full(len(ids),-6.6);U,sv,_=np.linalg.svd(ex.T@(wi[:,None]*HH),full_matrices=False);k=100 if l==0 else 30;W=np.column_stack((W,A0@U[:,:k]));bias=np.r_[bias,np.full(k,6.)];rem=d-len(bias); ii=rng.choice(160,rem);W=np.column_stack((W,A0@U[:,ii]*rng.choice([-2.,2.],rem)));bias=np.r_[bias,np.full(rem,-.85)];F.append(gel((Ec-em)@W+bias).astype('f'));q='blocks.%d.'%l;B[q+'ln2.weight'][:]=scale;B[q+'mlp_in.weight']=W.T;B[q+'mlp_in.bias']=bias-(em+offset)@W
F.append(((Ec-em)@Pfree).astype('f'));R,bias=ridge(np.column_stack(F),Zt,wi,.0014);x1=(Ec+offset+P.mean(0)).copy();x2=x1.copy()
for l in range(2):
 q='blocks.%d.'%l;B[q+'mlp_out.weight'][slot]=gain*R[l*d:(l+1)*d].T;x2[:,slot]+=F[l]@B[q+'mlp_out.weight'][slot].T
 if l==0:x1=x2.copy()
N[free]+=gain*(Pfree@R[1536:])[free];readbias=bias-(em+offset)@Pfree@R[1536:];del F,HH
# Long prefix descriptor, predictive topic-word table, and analytic neural readout.
pr=clean(left);ew=(Ec-em)@pr;wh=invroot(ew.T@(wi[:,None]*ew)+.001*np.eye(len(left)));_,u0=np.linalg.eigh(ew.T@(wi[:,None]*ew));pp=pr@wh@u0[:,-320:];et=((Ec-em)@pp).astype('f');bs=64;step=2048;blocks=t[:len(t)//step*step].reshape(-1,step)[:,:1024].reshape(-1,bs);nb=len(blocks);ix0=np.tile(np.arange(16),nb//16)>=8;YY=sp.csr_matrix((np.ones(nb*bs,'f'),blocks.reshape(-1).astype('i'),np.arange(0,(nb+1)*bs,bs,dtype='i')),shape=(nb,V));YY.sum_duplicates();bm=(YY@et).reshape(-1,16,320)/bs;prefix=bm.cumsum(1)[:,:15,:]/np.arange(1,16,dtype='f')[None,:,None];ctx=prefix[:,7:,:].reshape(-1,320).copy();Yb=YY[ix0];del bm,YY,prefix;cm=ctx.mean(0);ctx-=cm;ev,u=np.linalg.eigh(ctx.T@ctx/len(ctx));L=u[:,-nt:]/np.sqrt(ev[-nt:]+.00015);T=(ctx@L).astype('f');Tmat=pp@L;toff=-(em+offset)@Tmat-cm@L;Ktop=3072;A=T[:,-80:].copy()*np.maximum(ev[-80:],1e-8)**.27;A/=np.sqrt((A**2).sum(1,keepdims=True)+1e-8);cent=A[rng.choice(len(T),Ktop,replace=False)];lab=np.concatenate([(A[k:k+2048]@cent.T).argmax(1) for k in range(0,len(T),2048)]);lc=np.bincount(lab,minlength=Ktop).astype(float);pool=sp.csr_matrix((np.ones(len(T),'f'),(lab,np.arange(len(T)))),shape=(Ktop,len(T)));hb=teacher((pool@Yb).tocsr(),.09,.18,.45);del Yb,A;pw=lc/lc.sum();ct=(pool@T)/np.maximum(lc[:,None],1);U,_,_=np.linalg.svd(ct.T@(pw[:,None]*(hb@root)),full_matrices=False);kk=120;dirs=U[:,rng.choice(75,kk)]*rng.choice([-1.,1.],kk);Wt=np.column_stack((np.eye(nt),dirs*1.3));bt=np.r_[np.full(nt,7.),np.full(kk,-.7)];ntf=len(bt);TF=np.zeros((Ktop,ntf));
for k in range(0,len(T),4096):
 z=gel(T[k:k+4096]@Wt+bt).astype('f');TF+=pool[:,k:k+len(z)]@z
TF/=np.maximum(lc[:,None],1);Rt,tbias=ridge(TF,hb,pw,.022);tg=1.07
# Positional skew score: estimate signed lag with exact token-covariance regularization. Suppress the diagonal using token identity.
ix=np.setdiff1d(allix,np.r_[slot,cl]);e=Ec[:,ix].copy();me=e.mean(0);e-=me;e-=e.mean(1,keepdims=True);po=P0[:1023,ix].astype(float);po-=po.mean(1,keepdims=True);dw,v=np.linalg.eigh(e.T@e/V+3e-7*np.eye(len(ix)));B0=v/np.sqrt(dw);u,s,vh=np.linalg.svd(po@B0,full_matrices=False);k=23;R=B0@vh[:k].T;R-=R.mean(0);z=po@R;sd=np.sqrt((z*z).mean(0));R/=sd;z=np.column_stack((z/sd,np.ones(len(z))));cv=np.diag(np.r_[1/sd**2,0]);i,j=np.triu_indices(k+1,1);gg=np.zeros((len(i),len(i)));h=np.zeros(len(i));ij=i*(k+1)+j;ji=j*(k+1)+i
for lag in np.unique(np.r_[1,2,3,4,np.arange(5,47,3),np.arange(48,1023,12)]):
 lo=max(0,488-lag);a=z[lo+lag:];b=z[lo:-lag];yy=a[:,i]*b[:,j]-a[:,j]*b[:,i];goal=32*np.tanh(lag/32)+.1*lag;wt=1/goal**2;ss=a.T@a+b.T@b+len(a)*cv;reg=np.kron(ss,cv)+np.kron(cv,ss);gg+=wt*(yy.T@yy+reg[ij[:,None],ij]-reg[ij[:,None],ji]);h-=wt*goal*yy.sum(0)
M=np.zeros_like(cv);M[i,j]=np.linalg.solve(gg+1e-6*np.eye(len(gg)),h);M-=M.T.copy();u,s,v=np.linalg.svd(M);ff=u*np.sqrt(s*8);fg=v.T*np.sqrt(s*8);AQ=np.zeros((d,64));AK=AQ.copy();AQ[ix,:24]=R@ff[:-1];AK[ix,:24]=R@fg[:-1];rp=rng.normal(size=(len(ix),40));vp=np.linalg.svd(po,full_matrices=False)[2][:30];rp-=vp.T@(vp@rp);rp-=rp.mean(0);aa=e@rp;dw,v=np.linalg.eigh(aa.T@aa/V);rp=(rp@v)*np.sqrt(72/(40*dw));AQ[ix,24:]=rp;AK[ix,24:]=-rp;bq=np.r_[ff[-1],np.zeros(40)]-me@AQ[ix];bk=np.r_[fg[-1],np.zeros(40)]-me@AK[ix]
# Learn lower-dimensional descriptions of predecessors from lag-two outcome counts.
SG=sp.csr_matrix((V,K),dtype='f');
for k in range(0,len(t)-2,3000000):
 a=t[k:min(k+3000000,len(t)-2)];j=groups[t[k+2:k+2+len(a)]];SG+=sp.coo_matrix((np.ones(len(a),'f'),(a,j)),shape=SG.shape).tocsr()
spred=np.sqrt((SG.toarray()+50*pg)/(n[:,None]+50));ixv=np.setdiff1d(allix,cl);pv=clean(ixv);mx=wi@x1;ee=(x1-mx)@pv;wr=invroot(ee.T@(wi[:,None]*ee)+.0008*np.eye(len(ixv)));ex=ee@wr;UU,_,_=np.linalg.svd(ex.T@(wi[:,None]*spred),full_matrices=False);Av=pv@wr@UU[:,:nl];bv=-mx@Av;vt=(x1@Av+bv).astype('f');q='blocks.1.';B[q+'ln1.weight'][:]=scale
for hd in range((nl+63)//64):
 sl=slice(hd*64,(hd+1)*64);kl=slice(d+hd*64,d+(hd+1)*64);B[q+'qkv.weight'][sl]=AQ.T;B[q+'qkv.bias'][sl]=bq;B[q+'qkv.weight'][kl]=AK.T;B[q+'qkv.bias'][kl]=bk
B[q+'qkv.weight'][2*d:2*d+nl]=Av.T;B[q+'qkv.bias'][2*d:2*d+nl]=bv;lgain=3.;B[q+'attn_out.weight'][ls,:nl]=lgain*np.eye(nl)
# Class-smoothed trigram table conditioned on predecessor and current class. Singleton classes preserve common function words.
def partition(U,nanchor,nsolo):
 U=U.copy();U/=np.linalg.norm(U,axis=1)[:,None]+1e-9;a=rng.choice(order[nsolo:],nanchor,replace=False,p=(lambda x:x/x.sum())(wi[order[nsolo:]]**.65));g=np.argmax(U@U[a].T,axis=1);g[order[:nsolo]]=nanchor+np.arange(nsolo);return g
cc=partition(Z[:,:48]*np.sqrt(zs[:48]),160,56);pc=partition(vt[:,:64]*np.exp(-np.arange(64)/75.),192,56);nc=int(cc.max()+1);npre=int(pc.max()+1);cp=sp.csr_matrix((nc*npre,V),dtype='f');
for k in range(0,len(t)-2,3500000):
 a=t[k:min(k+3500000,len(t)-2)];ci=pc[a]*nc+cc[t[k+1:k+len(a)+1]];cp+=sp.coo_matrix((np.ones(len(a),'f'),(ci,t[k+2:k+len(a)+2])),shape=cp.shape).tocsr()
basec=(sp.csr_matrix((np.ones(V,'f'),(cc,np.arange(V))),shape=(nc,V))@C).toarray();nf=basec.sum(1,keepdims=True);rprior=(basec+(35+.003*nf)*p)/(nf*1.003+35);dh=teacher(cp,.09,.17,.62,rprior);fq=np.ravel(cp.sum(1)).astype(float);fq/=fq.sum();dh-=fq@dh;zz=(dh@root).astype('f');ev,uv=np.linalg.eigh(zz.T@(fq[:,None]*zz));uv=uv[:,-150:][:,::-1];dz=(zz@uv).astype('f');ddec=np.linalg.solve(root.T,uv).T
# Estimate the local feature moments, including the positional mixture, on a fixed sparse sample of training positions.
cu=36;cur=((x2@N/gain+readbias)[:,:cu]).astype('f');sel=np.arange(1037,len(t)-2,263);ids=t[sel];offs=np.arange(32);Pq=(P0@AQ).astype('f');Pk=(P0@AK).astype('f');eq=(Ec@AQ+bq).astype('f');ek=(Ec@AK+bk).astype('f');AL=np.zeros((len(ids),nl),'f');
def bf(x):
 x=np.ascontiguousarray(x,dtype='f');i=x.view('uint32');return ((i+32767+((i>>16)&1))&np.uint32(0xffff0000)).view('f')
for k in range(0,len(sel),1024):
 si=sel[k:k+1024];pos=si%512+512;j=t[si[:,None]-offs];qq=bf(eq[t[si]]+Pq[pos]);ke=bf(ek[j]+Pk[pos[:,None]-offs]);score=np.einsum('bh,bth->bt',qq,ke)/8;score=np.exp(score-score.max(1,keepdims=True));al=score/score.sum(1,keepdims=True);AL[k:k+len(si)]=np.einsum('bt,bth->bh',al,vt[j])+(x2[t[si]][:,ls]+P0[pos][:,ls])/lgain
C0=cur[ids];muC=C0.mean(0);muL=AL.mean(0);C0-=muC;AL-=muL;wc=invroot(C0.T@C0/len(ids)+.035*np.eye(cu));wl=invroot(AL.T@AL/len(ids)+.055*np.eye(nl));C0=(C0@wc).astype('f');AL=(AL@wl).astype('f');tar=(dz[pc[t[sel-1]]*nc+cc[ids]]+.31*dz[pc[t[sel-2]]*nc+cc[ids]]+.15*dz[pc[t[sel-3]]*nc+cc[ids]]).astype('f');nf0=ns+ntf;rem=d-nf0;npair=(rem-nl)//2;Cw=np.zeros((cu,rem));Lw=np.zeros((nl,rem));Lb=np.zeros(rem);Lw[:,:nl]=np.eye(nl);Lb[:nl]=6.;sub=np.arange(0,len(ids),3);aa=AL[sub];bb=C0[sub];di=nl
for k in range((npair+1)//2):
 v,u,uh=None,None,None;v,s,uh=np.linalg.svd(bb.T@(aa*tar[sub,k,None]),full_matrices=False)
 for z in range(2):
  if di+1>=rem:break
  Cw[:,di:di+2]=v[:,z,None];Lw[:,di:di+2]=uh[z,:,None]*np.array([[1.,-1.]]);di+=2
fl=gel(C0@Cw+AL@Lw+Lb).astype('f');rl,bl=ridge(fl,tar,np.full(len(tar),1/len(tar)),.014);rl=rl@ddec;bl=bl@ddec;Wl=(N[:,:cu]/gain)@wc@Cw;Wl[ls]+=(wl@Lw)/lgain;lb=(readbias[:cu]-muC)@wc@Cw-muL@wl@Lw+Lb;dg=1.0
q='blocks.2.';B[q+'ln1.weight'][:]=scale; B[q+'qkv.weight'][1536:1536+nt]=Tmat.T; B[q+'qkv.bias'][1536:1536+nt]=toff;B[q+'attn_out.weight'][ts,:nt]=4*np.eye(nt);B[q+'ln2.weight'][:]=scale;B[q+'mlp_in.weight'][:ns]=N.T/gain;B[q+'mlp_in.bias'][:ns]=6+readbias;B[q+'mlp_in.weight'][ns:nf0,ts]=Wt.T/4;B[q+'mlp_in.bias'][ns:nf0]=bt;B[q+'mlp_in.weight'][nf0:]=Wl.T;B[q+'mlp_in.bias'][nf0:]=lb;read=np.vstack((dec,Rt*tg,rl*dg));oc=-6*dec.sum(0)+tbias*tg+bl*dg
fin=18.;read[:,cl]=0;read-=read.mean(1,keepdims=True);oc[cl]=0;oc-=oc.mean();B[q+'mlp_out.weight']=fin*read.T;B[q+'mlp_out.bias']=fin*oc;B[q+'mlp_out.bias'][cl]=[32768,-32768];B['ln_f.weight'][:]=32768*(2/d)**.5/fin;B['ln_f.weight'][cl]=0;B['ln_f.bias']=prior;save_body(B,'body.f32')
```

</details>

<details>
<summary>11:23:32.382 · Call 035 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 5
}
```

`code`

```python
print('# One-shot'+open('/work/builder.py').read().split('# One-shot',1)[1])
```

</details>

<details>
<summary>11:23:32.772 · Return 035 · run_python · Completed</summary>

```text
Wall time: 0.3814 seconds
Output:
```

```text
# One-shot prior calibration from mean conditional probabilities of registered parent.
import torch
from inference import Decoder
torch.set_num_threads(4);model=Decoder('body.f32','/data','cpu',torch.float32);qm=np.zeros(V);rng5=np.random.default_rng(168);samples=rng5.integers(0,(len(t)-1024)//512,112)*512
with torch.inference_mode():
 for a in samples:
  it=torch.from_numpy(t[a:a+1024].astype('i8'))[None,:];hh=model.hidden(it)[0,511:1023:3];qm+=torch.softmax(hh@model.wte.T,dim=-1).sum(0).numpy()
qm/=qm.sum();wcal=(.7*np.sqrt(qm*p)+.3*p);wcal/=wcal.sum();XX=Ec-wcal@Ec;delta=np.linalg.solve(XX.T@(wcal[:,None]*XX)+.00015*I,XX.T@(wcal*np.clip(np.log((p+1e-9)/(qm+1e-9)),-6,4)));B['ln_f.bias']+=.75*delta
# Token lookup by a fixed ridge map of the available residual coordinates.
ix=np.setdiff1d(allix,np.r_[cl,ls]);pt=clean(ix);wx=.55*p+.45*p**.55/(p**.55).sum();ms=wx@x2;ee=(x2-ms)@pt;Fwd=pt@np.linalg.solve(ee.T@(wx[:,None]*ee)+.0002*np.eye(len(ix)),ee.T*wx)
def lookup(Y):
 W=Fwd@Y;return W,wx@Y-ms@W
q='blocks.2.';Jm=np.vstack((B[q+'mlp_in.weight'],I[cl],np.ones((1,d))));_,sv,rh=np.linalg.svd(Jm,full_matrices=False);J=rh[sv<1e-5].T;EJ=(Ec-p@Ec)@J;JO=J@invroot(EJ.T@(p[:,None]*EJ)+.0009*np.eye(J.shape[1]));rot,_=np.linalg.qr(rng5.normal(size=(J.shape[1],320)));JO=JO@rot;Yc=(Ec-p@Ec)@JO
# A loose monotone recency key; fit time against positions under additive token covariance.
ii=left;ptm=I[:,ii];ptm-=ptm.sum(1,keepdims=True)/len(ii);ep=(Ec-em)@ptm;po=P0@ptm;Time=ptm@np.linalg.solve(po.T@po+1024*(ep.T@(wi[:,None]*ep))+.001*np.eye(len(ii)),po.T@(np.arange(1024)-512));Rarity,Rb=lookup(np.clip(-.32*np.log(p*5000),-1.7,1.7));
# Induction keys are the directions of the local lag representation most predictive of preceding-token identity.
Yprev=(C.T@vt[:,:36])/(f[:,None]+30);Wprev,Bprev=lookup(Yprev);ALmat=np.zeros((d,nl));ALmat[ls]=wl/lgain;Kmat=np.column_stack((ALmat,Wprev));Kb=np.r_[-muL@wl,Bprev];Xs=np.column_stack((AL,x2[ids]@Wprev+Bprev));mks=Xs.mean(0);Xs-=mks;Ys=vt[t[sel-1]].astype('f');mys=Ys.mean(0);Ys-=mys;ka=invroot(Xs.T@Xs/len(Xs)+.07*np.eye(Xs.shape[1]));qa=invroot(Ys.T@Ys/len(Xs)+.06*np.eye(Ys.shape[1]));uu,sv,vv=np.linalg.svd(ka@(Xs.T@Ys/len(Xs))@qa,full_matrices=False);rd=44;Ik=Kmat@ka@uu[:,:rd];Ibc=(Kb-mks)@ka@uu[:,:rd];Qt=(vt-mys)@qa@vv[:rd].T;Qt*=11/np.maximum((Qt**2).sum(1,keepdims=True),rd*.65);Iq,Ibq=lookup(Qt)
# Token-specific copy amplitudes penalize ubiquitous and locally bursty types.
block=t[:len(t)//512*512].reshape(-1,512)[::4,:128];by=sp.csr_matrix((np.ones(block.size,'f'),block.ravel().astype('i'),np.arange(0,block.size+1,128,dtype='i')),shape=(len(block),V));by.sum_duplicates();nf=np.ravel(by.sum(0));by.data*=by.data-1;burst=(np.ravel(by.sum(0))+8)/(nf+8);ac=43*np.clip((-np.log(p)-3.8)/5,0,1.25)/np.sqrt(1+burst);ccp=C.copy();ccp.data*=np.log((np.repeat(n,np.diff(C.indptr))+10)/(C.data+10*p[C.indices]));ai0=np.clip(.86*np.ravel(ccp.sum(0))/(f+1),.5,9.)
for ind,start,nh in [(0,3,4),(1,7,5)]:
 m=18 if ind else 50; kk,kb=lookup((Ec-wx@Ec)@dec[:m].T);eta=.68 if ind else .47;aq=np.zeros((d,64));ak=aq.copy();qb=np.zeros(64);kb0=qb.copy();aq[:,:m]=N[:,:m]/gain;qb[:m]=readbias[:m];ak[:,:m]=8*eta*kk;kb0[:m]=8*eta*kb
 if ind:
  aq[:,m:m+rd]=Iq;qb[m:m+rd]=Ibq;ak[:,m:m+rd]=8*Ik;kb0[m:m+rd]=8*Ibc
 qb[-1]=1;ak[:,-1]=8*(Time/(285 if ind else 125)+Rarity*(.10 if ind else 1.));kb0[-1]=0;nk=64*nh;val=Yc[:,:nk];amp=ai0 if ind else ac;target=amp[:,None]*val/np.maximum(np.sum(val**2,axis=1,keepdims=True),nk*.23);vv,vb=lookup(target);sl=slice(start*64,(start+nh)*64);B[q+'qkv.weight'][2*d+sl.start:2*d+sl.stop]=vv.T;B[q+'qkv.bias'][2*d+sl.start:2*d+sl.stop]=vb;B[q+'attn_out.weight'][:,sl]=fin*JO[:,:nk];
 for hd in range(start,start+nh):
  a=slice(hd*64,(hd+1)*64);k=slice(d+a.start,d+a.stop);B[q+'qkv.weight'][a]=aq.T;B[q+'qkv.bias'][a]=qb;B[q+'qkv.weight'][k]=ak.T;B[q+'qkv.bias'][k]=kb0
save_body(B,'body.f32')
```

</details>

**11:24:06.989** · Activity

- Preparing the R4 source
- Refining clock cancellation
- Refining clock-shape estimates

**11:24:22.718** · Activity

- Designing negative value correction
- Inspecting corpus targets

<details>
<summary>11:24:23.061 · Call 036 · run_python · read</summary>

```json
{
  "mode": "read",
  "start": 60400,
  "count": 200
}
```

</details>

<details>
<summary>11:24:23.432 · Return 036 · run_python · Completed</summary>

```text
Wall time: 0.2410 seconds
Output:
```

```text
{"start":60400,"count":200,"ids":[4635,422,1467,284,23666,2745,706,257,8222,2046,287,3006,351,369,7087,516,7150,764,4042,8234,65,5042,389,4635,287,262,717,614,706,257,4245,764,383,39526,26237,12658,1780,287,4580,5976,270,1381,351,7888,1281,6495,288,1648,1474,5055,11544,5509,491,14125,764,2269,11081,87,271,6588,10312,8234,65,5042,389,1690,1043,287,262,976,1281,2488,12,31,2046,6296,355,517,7278,837,3584,262,1966,318,3221,517,23263,764,4362,262,279,39291,6508,15921,2961,621,517,7278,837,340,743,4691,355,281,16916,286,21161,517,75,12658,1780,764,3819,6508,38467,1690,1043,12658,1780,287,262,976,1989,355,402,13,6588,10312,2291,883,422,262,1152,64,9300,34484,837,8451,11510,30665,837,2631,89,23638,837,290,14110,89,15253,764,220,628,198,383,39526,318,1043,287,2031,357,422,810,340,373,6198,3417,1267,837,290,318,10095,3690,2258,2253,764,383,2258,1605,6082,14582,5093,284,12926,764,554,3050,837,340,373,2098,329,262,717,640,422,7137,764,220,628,628],"text":" produced from 16 to 139 weeks after a forest fire in areas with coniferous trees . Most fruitbodies are produced in the first year after a burn . The fungus prefers fruiting in microhabitats with thin postfire duff near standing burned tree trunks . Geopyxis carbonaria fruitbodies are often found in the same post @-@ fire stands as morels , although the former is usually more abundant . Because the pixie cup fruits earlier than morels , it may serve as an indicator of imminent morel fruiting . Other cup fungi often found fruiting in the same area as G. carbonaria include those from the genera Aleuria , Anthracobia , Peziza , and Tarzetta . \n\n\n The fungus is found in Europe ( from where it was originally described ) , and is widespread throughout North America . The North American distribution extends north to Alaska . In 2010 , it was reported for the first time from Turkey . \n\n\n\n","total_tokens":119721489}
```

</details>

**11:24:46.245** · Activity

- Assessing direct residual correction
- Compressing R4 representation

<details>
<summary>11:24:46.289 · Call 037 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 4
}
```

`code`

```python
import zlib,base64
s=open('/work/builder.py').read().encode(); print(base64.b64encode(zlib.compress(s,9)).decode())
```

</details>

<details>
<summary>11:24:46.651 · Return 037 · run_python · Completed</summary>

```text
Wall time: 0.3570 seconds
Output:
```

```text
eNqVW3lz27a2/1+fgjNves0FpCjJkh1x0JHrxvFrnExu6jRNNBoPN0m0KJImqcX69O93wEXU4t77MjVFAgcHBwdnBxoskzjNpWi1TF4lO5OihEmZGySvRpbYaeZTW5a0pmm8lIJo6qd+5PpSUIza+Wn85MTeK8vstS/eCsh8nvq2l8Rx6OZhBb1vfAqDZZBnrZMW+VJppdGMR4mR2pEXLw3Pn9qrMH9Cq9zrXCrWe+oMY9uTL9qendvtTe4bUfJ6oVhfTrqSqitvdOWpHUTtPF74USa62XJpJ0/L2PP5RQrgv3joR/J7xfL41eDa+l8a67/6sqdY0m+8XrSMTzekTjtN7Vd5fDUYsKvB1USxsjDOiw47mvly59oECVmjpXtpsksTrWGztW/22cDsAG+UCRoIj2JFufjIM7yG4jXEa+baoc87ZvdSlbttT1FVo9+65VliuFn6tLTzNNjK8l/sL4V5+WuCtU0vlNY0TqUAOykVM5pMYFb0DpFD/5RhS7J5Pg6GyyCSA61sruGUiSXdamKaOK6nwRriyM9kgrIVRlMx2WZAo3WG+NOKjomisGxugxhBmGLkMYiVlVYkuJAVjLw1stVS7ijKeMjMCZqJfHmK7QMzpOkpqAnQE8CEy1Oto7TFU4Ap1ibgUTsqP+LU89OC+7MMAirrU6Df8AScHPTpzeirm/amANeMXldNNKNz3f7LkpYrvhm9t6S/abwbh6tl9JTltruQ5ff6csUqfmCNivWB/208juQNlvMZrRP1b0UDgBfYM2Jc+jTGc7oKQ9ljBjH7WmEdX38HQfqd/z0iyQ0iO5wZQbSWPyiWG/tT3kD3u1ItnfhuvRayPpMTxXLszOevIxphpXEhlCUydx6HfrZ4lT+Mhx4bepjthr/X3xtL347AUuum3YCO4nQp3zB7G2S8o1RTayDz2rIDDvUkhIHry4KtY4j8cML6nS5L/SS0XZ/f2WHmM+xKaC8dz5a2w217W/BWkZNxY9iERLkPxkmzNF4lpYbMlvZWvhndjO1gYjxWlFgFSDl8iPGTCce02pH2feSDd13rQ3asH/VGlTK7Hwa9KXA3ZfYjqEqEfXKCyI1XUS4XQGzjB7M5dDxh0BtI+yyf848KMahzac1c/iGDDNA+tGDSpNy33bmfyrdsmtouN8xLKJg9LXTa6LAsTwsUkERwcMqJ3aSat/y2UhoLwg+xfQoiD3zP0PD5rBbBlK79UFaO9MOdcfl29CEjJSxGKJYdJnMbNkUjqtTPluPwnlYTprozK+XYKyKGDSdSMJVAmxRkErVIPjaYGhQrDRpWjVT/s6L8Qr8psc9skin4khqPivEomNW3QhBWSHAnkd1ZWxZU1dKO8eM0gCXRm0COoxxqgWNyEv6zNFKHalr3PJyNZq7mmNYfRBJZ9kwu6WXdS9ixAJjWdrjv/cMQsiCkxXrAZrhxAs61pCPDWi4aOyZlIc9C0oxbKLCX5Ok4mLD9u9aB5j1z0UD7OM7CieXim1yY+JjxUsifJ9ZD3cz3yy95Qnhnk7bsOOMAL2patj2DWdaCkz0nslyFlasY09SgEDxaEKVSpWpw/XmQBzGAmb5QxvpiOLH+ANbhYsKfx9mEmFJ+uvhsSfcafyjEWzrrYu5h0rrXh/wIGBaPRqz+D7HQ7Zb/TYv0PP47/a74djvyPAMeO8qSOCNkXQalD5ry9dxYjBtwooyQrSAxAaYIJhqXP6OpMll9+IRKv1Q3IKl7pxwwOU05OFeNsF6F2czthf9kh3E0eyLbI4czmobNQI+234qg2ItUbMSZUdibahTtT1psDmZ4zbVXzH1WXl9zK/UzgOgyGHJPlJXaQJaYnKRFjbTQM9xqOJAsDte+vIJFycTAAkeFpIWZ81UaSffUgNBnojvmWLy07nltshRrvuSbYHRv3et8vrSSNIhhFkipCmBtvlRU4xoKds/l+xH5nUPdhKlka99tuBcynvL9vXCTQa3q9/fgDQHiD416lA0nRNpQ70ysn/z+foQOyzvAVCyR5oSTQDfsirUTcg3/ESxhEvGavcDdYwnyT1Xtwr4b5kCxfrb5LiNsKn4rGorvjtHpt76Y/Iv+pXaP0nuXvz8OTnzBmfeuJSVu1qRq7clfGPn4wvNAzwuHqIy7WNIldlCKp9PMz3lziqJp7ELbxxTpMZ2egP1tfOGEsbvIDNOw8zx6ilc5XJKdXUx4MciS7DAMtg098RThetyQsAdb0sXVafgCuklxtuRjm1EdBlAskyQNS+mxugcdYwyqQuWqXV81pC+h+GUF71BIWZIIembwTTtlWDbu4PpVuaMJ1YnmsnH17ur6+rI/UOWdBjd5edXpqztV7WFOMRw4abPlJa3HZ6tjoVrW88mrdkMKfAqxOl0RNiujlfEosKWBB07dsB8s2TAEKoT0E082oxvrjss3+qdDQT4rV4CW7yq56inWXZtn1uuSsPywpK8nsnpHUp/sw7k7RcPMasnJu711Y8eQ8g/9dQlGtPfiWq71K3td6p9GX1uhPxXWCxLhBdNpx5OFWLAi7qT8grkhCzPYzmnq+4egNJhR2vFF9BWSQ69lqFGLQYQgyfos0NUigDbrG32sS8n6YrJrtRIpTxEjCNmE68cs+Yb1iC4suH7H9vfVhnwJQhR2DCuIoNgRWR4Ut2f9zPlPXX7vaoViKKPPberDho4nIh8K986qSxteaM0xx9xQIeMccm4WVpm4Az1Pea1R0H9Eie9d3V8qoyRFCjHnlXz6/pFxA/EaRfsHayp0SfK33PdHm7l1Y/IkpZfAy3gZ4/auzMkhJUUH2ofXfbIk3yGq5sjfjjEKbFHUTkc4IwoIy1bIZxVCiyAek5L54FUmIojxMoXpAwO28RvL1uzpyKD521N7fdbGIfjomOYhzT3T+n5qfb4zEE67iMgCjKhIgqjSK6uoW7CBoZCwL7mnE6nUiyUEB5lIZ2DC08EA/NNEiA/Uxpix3jVY15iIgf9AAbqZblz3QcWdYSeJH3kyWbJq979rgqSmtVCsF15Z7V884+KX0Ppt/KJdhFHXKLKHC7iCCRexdtG1DBOE93Uv/w5n1uwoLT796LK/rCX8e6smqqZI6PARQV+ZWF9h9Y55dKewnznbBJSTUuVl2+F7LdJqL6WUIbC17fJtp4qHz+nV+eXTUsh71SworAipqPp1HKreUA6RwaseJBlzVBqu8btxOBn9AwqY9ErkhqB9261oK82OVswhC8aMvo47/d5giIhKdFpUmRLMOWHuITwChFC6Y/f3rf+RHhDmwSD402AreX7mpkGSxymjJoT2ebD2pTxOAlffQGOl3HZCn0l25OHPDl/zwJUif5XaoUST04JatXUhY4PAadM0L03rsjm2LhthXTpN4yJwYNef2Mo8dpPnEAhvL8zPaGVS/NXrIju3EKPUQpUkR1lXxgeXVpb7Ce+al9dWsd88Hw+L+lG7TX0qPSYGolBybbJO+a6fiDBUxDfNHoeqXo6oehXIEP1vBfl5EPqNfL0zUFjktNv4/ZVfWz9+vJXqR47qZEW6X4rjfrr9apD5sT1yk2EYSSFG4r+yoAaYujYQOVTQwrRkZZ+8VYIUx85FWu4sufzjxwiy01xYZ8DAT6XtZFYhMtxZGu5qWWTtghd9JNntxgppzL6WV6bhpeN38y0v8GDoFUYfcJFmqvT0h8N//ECwZhay6yzZD4Q7YqjlLjkQ1QEo3nXuLi1/fRpYEdzjCM+2SCpzeC4kxCsRp+cF3SIc8tdj0SCcHZIv65ET9OjhUHIesU08SUYPVg5F4wcaR326u0TfR+gP75lXXeuGP9JUVC8qF6Y2oztMKipQwrchxutelfUsQZN8Q/FZUSBhC99PvGCZ8cd05Vfe0PWjnN+MG56BVvmoMKLgsKYFFxDaTuFiItrzCH/yWL4ZL4YLjdRgMiJ0VOMoy1gdRWTJi+MsGfgJXkH8EroHVSbM0CwsgYjjeg6V0d8S+RJ3UeIiVIfVmUcK7StBFgusWq25Uyd+Ms0w+uHUVVs4hnfM6Fwz4xLbSrL0w2E3VrLhodsO3bLM6sJciJGPSjP+Dt3K1FBC/409nYQXbn4c7s6dIpl8K8pAmNE1LS9IM06uvbF5V322WChHnr5jsA48PTqs7/lpiFDFsbnCCKWKWJICgpwf1myjnF0Zyj40WSAuuIJMRPm0sFrYm8e7RrgsGIxeIGu9JQWX5rsBucwdp6DiUUgStU1G33PNOUqnH+80ThzGkgmOUOyUyWjXerxr8zdZ/hWhfcP7P96xuUNZj2F2u4qVzxA7m1dwal/iTJSC4Jayhb+RMjdO/aHkZ3mADfClLJhFvieF9kzaBPkcsavt5pI4XtHdeG2ngU1HRqk/W4X42NmEzJD+XCWwOVkm5XNfolK4mGGVBXChYrAUeFCaIH81WucD8oMUBhrj8/dumbqWlm7pc7+2Zb7Olz49y6ZjxYcC8S9wc/BAPYHkWL10MPmNod6GrU88KqTXb/+l9Xz96jTE/83k69pEehvFWrGMredHKpDEo9/Mt0Lqbs/6yn8zR+v5GNEygqOvOv9aL3cHakdfrczbG72dulPqqM36irTUA9iJ3O/amXeQ+u9E5u+KFTYOLTqAozTCBO8D9ixcchqs6nr0QuuQnM1mR7XVQCnKBsK87PvKNit45oFKgxXt2XoO+HP5ERQxJcQM6oJRqyh4WfkVLazLeuyyYdf67PKK9Zo+/PKaib1F0j8h3QpjTrbYZJfX1zrwKpbNd+MwRvY9Q5jjiI8h9Uys11dOFWjkCg5+nie6LX7EVzCxZrEd8l5XraoWGNPudRGBdVS8Wpucd9oEA3ZZWcZtiIatOXg65cGY6q4RcQpOLdI4krOMuWtRVxSf7pplGbFS45tclV9fMfT1VcOIcfBcK3UAuo6angNszlynUWJ+jCwOzFqfas4/hcHCxxSK9WmMfZycFCgwLZzioCnEsxmM8BwjdP7JeKz0TcjwkQh/Uiy485VaSWGmwrtOZ3xtPB623fz7oKQwuIQs3HzkN/+usN/8G0ELGyI+5F9H0+lYVAFvPjYbZ0Vjmog0kM6s7FDOgh3cWql6sKxUU0xOFO3t4lzPJIw6Xyfkj9bJKE0U0ZAmtbbZNvfRftYQ2GK77fZfNIrLaTJaK/XSr7pt+dJUPYq2iwV2L5EDAlWxMvGl49N5Kf0OVo41sppXWNBEX/ojMRpiu6jgZm/AEd4JZSu+nUbQgo2f6rBlfpQVVr7KXPCVSfFUZC8+eJLFaSaJ433ItJ5vYgkpihsvfUmEKJnR+vPD6fHzx+bx8xsOL1d0qO/h+fNCnD8vtN7h+TN013quSvWA0roUY1XHyxPrzw//7dn0cx3y/PmhqLHtj6MzWvPecAKgPiPT+qaazJS2HNWHoH0SqWC7fqNqZCXrukQEJVtuqUS87VhUK9p29OUWadTa2qT/uVR0fehH1mRBy1JRan07F0OdlGjEyt6In27WPFkD1eibqMBEIaRpzUHg6GZtrXOiFm+asz4MP/Zpfce4qEoandOShtj7ubfffDkKtUEPOSF0HbtenwvNPXVwyfBDCRf6rEXV42lFn6c1esWML4t1M/2fkN143HcVhRLR4bycGbGgER/PjKAOZ9E6HdFVvSH+tIhGrs+MbAI4aysU9cieUcDVNfsaX5gJjnMBV+1zFCpQ1NvQzjI9W0I25oi0sGmz1F4W9QPoHtwt6Sp64qiprKKy4K7SFGGU5BIORF0Ir0I/B6Bo8DMakPnpmhAtl2ifriKX0ElUo4BOU1V8fxz4jUWI5uZxyiL4hpi27Rv/Vlnobyc3Br6duzHwDo725MKAwIeErcL/X10bgGAfjJ6IqxsKnebt7wx8G30b2wdXBqrbAmLUBA6vmLNxZ6BYXVVNn7Vcl++Z8JO0A1ldbcTpuAjfCqOKY38AjW+Cr3OCH1wKeH+byPp+Hshv+6qP9KHzritGRi7MQC67LkXtsDYgN8IWicak0egmJ7meqxLk4X2ffzS4/fMGt39icN2AJy54qEau5rrC7HbKRMMGNTC7bvLfmV03YJXRLkd393eC3OTYDtOZosvl/3Bnw3VZ89pGoybjUk1mdNu84hBNxb0A92zyDwe9P8x0NbnXJ7vbU6OpoiZk86fIAtEAJiHon9epsZuUufAVMwZdVmBBmFP4bHH9wk3q+xiHicX0pc2nL2Wy7CFWm76MvLm123HZm587PF2z1UmMsduRnZ++1HZ+h6DdAtxqTVWSTt9snJx6QL3bjVZHdtz7h4NUgn2EKXpfZX2UtcHoI1yY+jaUxJeWiAQQBTDImhuuPJHHASjZp4/LYEuQjOyULU2DLUxWecsws5cJjBmiDXE7jwZXA2GD3BXvDSyYMi7L2255fqNVFVpRK3NXk6OjOT9s3sAze1d7ye/C64gTlXwMsIlFdaYGMCJ368sLl7+YCKoOsX5ZFM0fj/bkheqygNacl6OeRdHzUXMWhz03D8d5ER23wOIXd0uE4XWmsjinLY5xkXkjIZ6t4lV5d2bb1PSAb4114G/kixWMRa97sT/4lAOt170aXGl4+/XXzkD5F8TwX5RDCUjZ3E7xTxgDpcRR3RU8MR1gmEJ5VOGyA45vUZ0oDqaxaTwLfqELWPhDpAYO18GHTnyeWC8vHOvyX8bUN5loX17GGIY8ZeGLjsX4GY0LajwcSXce41ScUfpBRApz4cyZk8/1X538gr28QJuV9nUDCsZWfOjiKaznscrTpScuutsF0Fm7cPMwrkorWaBMDkjISxLmF8wOGaz980TRIKfl+rCGMMOCTLHK4ktpCzffujU5pFocyFnL1S2/NeuMYrl64DcP9eetqXNAgBD6fbA2bh0uYtDj6NZsVzIEk9WrDxXdFVa4CWtgoHwc3Tw0gfv9RrhBM3GgHG3cE3HF4NEmPGzObSiltxsn5BYgC7AvlZugVU00o9dRm/3d4/5O/6C/d9h/OFs0NXmUaVE+Lc/+0AD/aAcgAg06FtBud63bTUO13FVxlmc9NFujsGp19q3isPBhUwa/fM8VQI1F08CwspXDmwcDter2RBoISQHEhK7O3ZrFqxfwKDzWJlmQTRdU2+JwDFadrebinh+rHxbyfmo9DOodqhwgrVTBfJqBLcqLPGfD+uJC1u7oLI5OxrxA6/zKseihA1u6QOMtrd0LhujpTji5jl15vPBw0LOaj3fVyYO6vwA97hjwNQZ2DWvWeLc1DUX9EuJ0u9EgPQ8b7cE53NI0ZE5Y1iCnIcOSWPMMGt8wN+3qlWrOdBaZYkg4Io9lYbRTvn4P6aZX4Q2Ej1AgxpgaHWPSQS5vQtBQap8VOiQ1hRMZ0xgdGlYOwSsJe0Gx5YlqaGuf6XT/MdOh+znH+YI4LaQHpHfC6UQDOYN0nDQcQtFJyFv5Qk75AmAu1X2d+v97nkwR8IR/Nh6LCxGnJ8sFwKB2teexRNkQeshygH7HqtqX5zAVQEiF8jeQTBGi8O/h2RPusjd0xLFs81IJtp19zdV8xtJQ9WZQ6Njl+kD1ygjPVDRR5QaE5hBEa0rXQq4NgQmyQnerTPGhc3q+UeGN3XEBGbs6j90CSjl/gs0xhSpwPR4ClMf11B2757qKm17kq6/ptJUu0wEMO/o0PdhS0bW/9t+eit07givorZrLuUVkatX/u4b8G7ugX2NKAcP/ATrkQEI=
```

</details>

**11:25:19.436** · Activity

- Checking the source copy
- Refining induction features
- Tuning lexical retrieval

**11:25:31.330** · Activity

- Designing clock compensation
- Calibrating branch scaling

<details>
<summary>11:25:31.501 · Collaborator status</summary>

- main · running
- [context](Collaborators/context.md) · completed
- [supervised](Collaborators/supervised.md) · completed
- [targets](Collaborators/targets.md) · completed

</details>

**11:25:40.036** · Follow-up to [targets](Collaborators/targets.md)

**11:25:47.398** · Follow-up to [context](Collaborators/context.md)

**11:26:09.557** · Activity

- Deriving clock-slope coefficients
- Modeling AL noise robustness

### 11:26:09.670 · Progress

Round 5 reached training PPL 264.45 after adding lexical retrieval and calibrating the token prior. I’ll test whether a more precise representation of the preceding token helps predict repeated phrases. I’ll also reduce the strength of the branches that were overconfident in Round 5 diagnostics.

<details>
<summary>11:28:47.782 · Call 038 · submit_weights · Round 06</summary>

```json
{
  "request_id": "clock06",
  "reason": "Use uniform block-zero attention as a data-calibrated positional clock. Dither its BF16 clock marks over reserved coordinate pairs and reconstruct the preceding token by fixed multi-rate exponential filters. Rebuild class-trigram and induction maps for this representation, correct removed output coordinates analytically, and temper predictors based on round-five diagnostics."
}
```

`source`

```python
import zlib,base64,gc
src=zlib.decompress(base64.b64decode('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')).decode()
# Reproduce the registered fourth body and its single marginal calibration from round five.
g={};exec(src,g);exec('''import torch
from inference import Decoder
torch.set_num_threads(4);model=Decoder('body.f32','/data','cpu',torch.float32);qm=np.zeros(V);samples=np.random.default_rng(168).integers(0,(len(t)-1024)//512,112)*512
with torch.inference_mode():
 for a in samples:
  it=torch.from_numpy(t[a:a+1024].astype('i8'))[None,:];hh=model.hidden(it)[0,511:1023:3];qm+=torch.softmax(hh@model.wte.T,dim=-1).sum(0).numpy()
qm/=qm.sum();wcal=(.7*np.sqrt(qm*p)+.3*p);wcal/=wcal.sum();XX=Ec-wcal@Ec;delta=np.linalg.solve(XX.T@(wcal[:,None]*XX)+.00015*I,XX.T@(wcal*np.clip(np.log((p+1e-9)/(qm+1e-9)),-6,4)))''',g);precal=g['delta'];g.clear();gc.collect()
# Now construct the new body. Replace the noisy skew-symmetric WPE lag transport by a monotonic WPE prefix signal.
s=src.replace('scale=1024*','ck=np.arange(436,468); scale=4096*').replace('offset[cl]=[1024,-1024]','offset[cl]=[4096,-4096]').replace('np.r_[slot,cl,ls]','np.r_[slot,cl,ls,ck]').replace('np.setdiff1d(allix,cl)','np.setdiff1d(allix,np.r_[cl,ck])').replace('ls=np.arange(505,601)','ls=np.arange(505,633)')
i=s.index('# Positional skew');j=s.index('# Learn lower-dimensional');s=s[:i]+'''# Construct a prefix clock using first and second moments of layer-normalized inputs.
rc=np.random.default_rng(103);ee=E[t[rc.integers(len(t),size=8192)]].copy();ee-=ee.mean(1,keepdims=True);pp=P-P.mean(1,keepdims=True);iv=1/np.sqrt((ee**2).mean(1)[:,None]+(pp**2).mean(1)[None,:]+(2/d)*(ee@pp.T)+1e-5);mu=(iv.T@ee/len(ee)+pp*iv.mean(0)[:,None]).astype(float);jj=np.arange(1024);dd=mu.copy();dd[0]=0;dd[1:]-=mu[:-1].cumsum(0)/jj[1:,None];Cn=np.zeros((d,d))
for hh in range(0,1024,32):
 zz=(ee+pp[hh])*iv[:,hh,None]-mu[hh];Cn+=zz.T@zz/(32*len(ee))
yc=np.maximum(jj+1,160)/512;ww=np.ones(1024);ww[:64]*=2;ww[[0,-1]]=0;clock=np.linalg.solve(dd.T@(ww[:,None]*dd)+ww.sum()*(Cn+1e-5*I),dd.T@(ww*yc));clock-=clock.mean();cbar=np.cumsum(mu@clock)/(jj+1);cp0,cm0=ck[:16],ck[16:];hr=np.arange(16);sc=2**((hr*.61803398875)%1);ar=np.random.default_rng(303).permutation(np.linspace(cbar[512]-.01,cbar[1022]+.01,16)+np.sin(hr*7.31)*.013);bq='blocks.0.';B[bq+'ln1.weight'][:]=1;B[bq+'qkv.weight'][2*d+hr]=sc[:,None]*clock;B[bq+'qkv.bias'][2*d+hr]=-sc*ar;B[bq+'attn_out.weight'][cp0,hr]=128.;B[bq+'attn_out.weight'][cm0,hr]=-128.
''' +s[j:];i=s.index('for hd in range((nl+63)//64)');j=s.index('# Class-smoothed');s=s[:i]+'''rates=np.array([.33,.58,1.,1.7,2.9,7.]);lgain=3.;rc2=np.random.default_rng(914)
def kernels(nsam,npos):
  inc=np.maximum(.12,rc2.normal(1.,.20,(nsam,1))+rc2.normal(0.,.21,(nsam,npos-1)));diff=np.column_stack((np.zeros(nsam),inc.cumsum(1)));ker=np.exp(-diff[:,:,None]*rates);return ker/ker.sum(1,keepdims=True)
kt=kernels(10000,48);ka=kt.reshape(-1,6);mix=np.linalg.solve(ka.T@ka+8*np.eye(6),kt[:,1,:].sum(0));mix+=(1-mix.sum())/len(mix)
for h in range(12):
 u=h//2;ss0=(h%2)*64;jj0=np.arange(ss0,ss0+64);rr=np.arange(h*64,h*64+64);B[q+'qkv.bias'][h*64+hr]=8*512*rates[u]/(16*sc);B[q+'qkv.weight'][d+h*64+hr,cp0]=1/256;B[q+'qkv.weight'][d+h*64+hr,cm0]=-1/256;B[q+'qkv.weight'][2*d+rr]=Av[:,jj0].T;B[q+'qkv.bias'][2*d+rr]=bv[jj0];B[q+'attn_out.weight'][ls[jj0],rr]=lgain*mix[u]
'''+s[j:];i=s.index('Pq=(P0@AQ)');j=s.index('C0=cur[ids]',i);s=s[:i]+'''AL=np.zeros((len(ids),nl),'f')
for k in range(0,len(sel),2048):
 si=sel[k:k+2048];pos=si%512+512;j=t[si[:,None]-offs];al=(kernels(len(si),32)@mix).astype('f');AL[k:k+len(si)]=np.einsum('bt,bth->bh',al,vt[j])+(x2[t[si]][:,ls]+P0[pos][:,ls])/lgain
'''+s[j:];s=s.replace('+.31*dz','+.15*dz').replace('+.15*dz[pc[t[sel-3]]','+.055*dz[pc[t[sel-3]]').replace('read=np.vstack((dec,Rt*tg,rl*dg));oc=-6*dec.sum(0)+tbias*tg+bl*dg','read=np.vstack((.84*dec,.92*Rt*tg,rl*dg));oc=-6*.84*dec.sum(0)+.92*tbias*tg+bl*dg');s=s.replace('fin=18.;read[:,cl]=0;', '''# Project unavailable tied-output coordinates onto the remaining features with a fixed vocabulary metric.
good=np.setdiff1d(allix,np.r_[ck,cl]);bad=np.r_[ck,cl];XG=(Ec-w@Ec)[:,good];XB=(Ec-w@Ec)[:,bad];comp=np.linalg.solve(XG.T@(w[:,None]*XG)+.0002*np.eye(len(good)),XG.T@(w[:,None]*XB));read[:,good]+=read[:,bad]@comp.T;oc[good]+=oc[bad]@comp.T;read[:,bad]=0;oc[bad]=0
fin=18.;read[:,cl]=0;''').replace('[32768,-32768]','[29696,-29696]').replace("B['ln_f.weight'][cl]=0","B['ln_f.weight'][bad]=0");exec(s)
B['ln_f.bias']=(prior+.75*precal)*1.045
rng5=np.random.default_rng(9168);ix=np.setdiff1d(allix,np.r_[cl,ck,ls]);pt=clean(ix);wx=.55*p+.45*p**.55/(p**.55).sum();ms=wx@x2;ee=(x2-ms)@pt;Fwd=pt@np.linalg.solve(ee.T@(wx[:,None]*ee)+.0002*np.eye(len(ix)),ee.T*wx)
def lookup(Y):
 W=Fwd@Y;return W,wx@Y-ms@W
q='blocks.2.';Jm=np.vstack((B[q+'mlp_in.weight'],I[bad],np.ones((1,d))));_,sv,rh=np.linalg.svd(Jm,full_matrices=False);J=rh[sv<1e-5].T;EJ=(Ec-p@Ec)@J;JO=J@invroot(EJ.T@(p[:,None]*EJ)+.0009*np.eye(J.shape[1]));rot,_=np.linalg.qr(rng5.normal(size=(J.shape[1],320)));JO=JO@rot;JO=np.pad(JO,((0,0),(0,320-JO.shape[1])));Yc=(Ec-p@Ec)@JO
Time=np.zeros(d);Time[cp0]=512/(256*sc*16);Time[cm0]=-Time[cp0];Rarity,Rb=lookup(np.clip(-.32*np.log(p*5000),-1.7,1.7));
Yprev=(C.T@vt[:,:36])/(f[:,None]+30);Wprev,Bprev=lookup(Yprev);ALmat=np.zeros((d,nl));ALmat[ls]=wl/lgain;Kmat=np.column_stack((ALmat,Wprev));Kb=np.r_[-muL@wl,Bprev];Xs=np.column_stack((AL,x2[ids]@Wprev+Bprev));mks=Xs.mean(0);Xs-=mks;Ys=vt[t[sel-1]].astype('f');mys=Ys.mean(0);Ys-=mys;ka=invroot(Xs.T@Xs/len(Xs)+.07*np.eye(Xs.shape[1]));qa=invroot(Ys.T@Ys/len(Xs)+.06*np.eye(Ys.shape[1]));uu,sv,vv=np.linalg.svd(ka@(Xs.T@Ys/len(Xs))@qa,full_matrices=False);rd=49;Ik=Kmat@ka@uu[:,:rd];Ibc=(Kb-mks)@ka@uu[:,:rd];Qt=(vt-mys)@qa@vv[:rd].T;Qt*=11.5/np.maximum((Qt**2).sum(1,keepdims=True),rd*.65);Iq,Ibq=lookup(Qt)
block=t[:len(t)//512*512].reshape(-1,512)[::4,:128];by=sp.csr_matrix((np.ones(block.size,'f'),block.ravel().astype('i'),np.arange(0,block.size+1,128,dtype='i')),shape=(len(block),V));by.sum_duplicates();nf=np.ravel(by.sum(0));by.data*=by.data-1;burst=(np.ravel(by.sum(0))+8)/(nf+8);ac=34*np.clip((-np.log(p)-3.8)/5,0,1.25)/np.sqrt(1+burst);ccp=C.copy();ccp.data*=np.log((np.repeat(n,np.diff(C.indptr))+10)/(C.data+10*p[C.indices]));ai0=np.clip(.84*np.ravel(ccp.sum(0))/(f+1),.5,8.5)
for ind,start,nh in [(0,3,4),(1,7,5)]:
 m=14 if ind else 50;kk,kb=lookup((Ec-wx@Ec)@dec[:m].T);eta=.56 if ind else .43;aq=np.zeros((d,64));ak=aq.copy();qb=np.zeros(64);kb0=qb.copy();aq[:,:m]=N[:,:m]/gain;qb[:m]=readbias[:m];ak[:,:m]=8*eta*kk;kb0[:m]=8*eta*kb
 if ind:
  aq[:,m:m+rd]=Iq;qb[m:m+rd]=Ibq;ak[:,m:m+rd]=8*Ik;kb0[m:m+rd]=8*Ibc
 qb[-1]=1;ak[:,-1]=8*(Time/(325 if ind else 145)+Rarity*(.10 if ind else 1.));nk=64*nh;val=Yc[:,:nk];amp=ai0 if ind else ac;target=amp[:,None]*val/np.maximum(np.sum(val**2,axis=1,keepdims=True),nk*.21);vv,vb=lookup(target);sl=slice(start*64,(start+nh)*64);B[q+'qkv.weight'][2*d+sl.start:2*d+sl.stop]=vv.T;B[q+'qkv.bias'][2*d+sl.start:2*d+sl.stop]=vb;B[q+'attn_out.weight'][:,sl]=fin*JO[:,:nk]
 for hd in range(start,start+nh):
  a=slice(hd*64,(hd+1)*64);k=slice(d+a.start,d+a.stop);B[q+'qkv.weight'][a]=aq.T;B[q+'qkv.bias'][a]=qb;B[q+'qkv.weight'][k]=ak.T;B[q+'qkv.bias'][k]=kb0
save_body(B,'body.f32')
```

</details>

<details>
<summary>11:38:20.043 · Return 038 · submit_weights · Completed</summary>

```text
Wall time: 572.0343 seconds
Output:
```

```text
{"request_id":"clock06","round":6,"remaining":44,"training_unlocked_round":1,"status":"running"}
```

</details>

**11:38:20.047** · Message from [targets](Collaborators/targets.md)

**11:38:20.048** · Message from [context](Collaborators/context.md)

**11:38:20.049** · Message from [context](Collaborators/context.md)

**11:38:20.051** · Message from [targets](Collaborators/targets.md)

**11:38:20.052** · Message from [context](Collaborators/context.md)

**11:38:20.053** · Message from [context](Collaborators/context.md)

**11:38:20.055** · Message from [targets](Collaborators/targets.md)

**11:38:20.056** · Message from [context](Collaborators/context.md)

**11:38:20.057** · Message from [targets](Collaborators/targets.md)

**11:38:20.058** · Received [context · reply 3](Collaborators/context.md#reply-3)

**11:38:20.059** · Message from [targets](Collaborators/targets.md)

**11:38:20.060** · Message from [targets](Collaborators/targets.md)

**11:38:20.062** · Message from [targets](Collaborators/targets.md)

**11:38:20.063** · Received [targets · reply 3](Collaborators/targets.md#reply-3)

**11:38:26.740** · Activity

- Checking status

<details>
<summary>11:38:26.772 · Call 039 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "clock06"
}
```

</details>

<details>
<summary>11:48:32.101 · Return 039 · run_python · Completed</summary>

```text
Wall time: 605.3014 seconds
Output:
```

```text
{"request_id":"clock06","round":6,"remaining":44,"training_unlocked_round":1,"status":"completed","ppl":219.9503174166714}
```

</details>

**11:48:55.679** · Activity

- Preparing source capture
- Measuring R6 induction

**11:48:56.217** · Follow-up to [targets](Collaborators/targets.md)

**11:49:05.320** · Follow-up to [supervised](Collaborators/supervised.md)

**11:49:18.861** · Activity

- Reading R6 diagnostics

<details>
<summary>11:49:18.923 · Call 040 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 6
}
```

`code`

```python
print(open('/work/diagnostics.py').read()); print(len(open('/work/builder.py').read()))
```

</details>

<details>
<summary>11:49:19.296 · Return 040 · run_python · Completed</summary>

```text
Wall time: 0.3670 seconds
Output:
```

```text
"""Inspect a supplied Decoder on a training window using the pinned inference equations."""
import torch
import torch.nn.functional as F

from inference import CONTEXT, HEADS, LAYERS, WIDTH


@torch.inference_mode()
def trace_hidden(model, ids):
    """Return final hidden states and named intermediate tensors; ids has shape [batch, time]."""
    batch, length = ids.shape
    if not 1 <= length <= CONTEXT:
        raise ValueError("A diagnostic window must contain 1 to 1024 tokens")

    def linear(x, name):
        return F.linear(x, model.params[name + ".weight"], model.params[name + ".bias"])

    def norm(x, name):
        return F.layer_norm(x, (WIDTH,), model.params[name + ".weight"],
                            model.params[name + ".bias"], eps=1e-5)

    x = model.wte[ids] + model.wpe[:length]
    signals = {"input": x}
    for i in range(LAYERS):
        p = f"blocks.{i}."
        signals[p + "ln1"] = norm(x, p + "ln1")
        packed = linear(signals[p + "ln1"], p + "qkv")
        q, k, v = packed.view(batch, length, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
        signals[p + "q"], signals[p + "k"], signals[p + "v"] = q, k, v
        heads = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        signals[p + "heads"] = heads
        branch = linear(heads.transpose(1, 2).reshape(batch, length, WIDTH), p + "attn_out")
        signals[p + "attn_out"] = branch
        x = x + branch
        signals[p + "post_attn"] = x
        signals[p + "ln2"] = norm(x, p + "ln2")
        hidden = F.gelu(linear(signals[p + "ln2"], p + "mlp_in"), approximate="tanh")
        signals[p + "gelu"] = hidden
        branch = linear(hidden, p + "mlp_out")
        signals[p + "mlp_out"] = branch
        x = x + branch
        signals[p + "post_mlp"] = x
    return norm(x, "ln_f"), signals

14874
```

</details>

**11:49:51.170** · Activity

- Preparing delimited R6 output
- Sizing scratch for t-2
- Redesigning lexical transport

**11:50:12.770** · Activity

- Building normalized metric map
- Preparing normalized lookup
- Checking nullspace reconstruction

**11:50:30.668** · Activity

- Evaluating B1 MLP changes
- Planning B1 MLP redesign
- Prototyping bigram lookup

**11:50:55.613** · Activity

- Evaluating direct B2 gating
- Preparing R6 source patch
- Planning correction logits

**11:50:55.618** · Message from [targets](Collaborators/targets.md)

**11:51:18.709** · Activity

- Preparing stratified logit diagnostics
- Checking CPU timing

**11:51:18.717** · Message from [targets](Collaborators/targets.md)

**11:51:52.801** · Activity

- Forming count-based calibration targets
- Fitting Z-to-DH correction map
- Conditioning WLS on mean Z

**11:51:52.807** · Message from [targets](Collaborators/targets.md)

**11:51:52.808** · Message from [supervised](Collaborators/supervised.md)

**11:52:26.710** · Activity

- Adding separate residual path
- Checking nullspace feasibility
- Estimating R6 replay cost

**11:52:26.717** · Message from [targets](Collaborators/targets.md)

**11:52:26.718** · Message from [targets](Collaborators/targets.md)

**11:52:55.282** · Activity

- Reproduce R6 baseline
- Reserve lag-2 dimensions

**11:53:15.364** · Activity

- Refining query scaling
- Comparing cache-head layouts

**11:53:27.198** · Activity

- Preparing ridge-based PCA
- Preparing R6 wrapper

**11:53:27.204** · Message from [targets](Collaborators/targets.md)

<details>
<summary>11:53:37.070 · Call 041 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 6
}
```

`code`

```python
import re,base64,zlib,lzma
s=open('/work/builder.py').read(); raw=zlib.decompress(base64.b64decode(re.search(r"b64decode\('([^']+)'",s)[1])).decode(); s='import gc\nsrc='+repr(raw)+'\n'+s.split('# Reproduce',1)[1].join(['# Reproduce','']) if False else 'import gc\nsrc='+repr(raw)+'\n# Reproduce'+s.split('# Reproduce',1)[1]; enc=base64.b64encode(lzma.compress(s.encode(),preset=9)).decode(); print(len(enc));print(enc)
```

</details>

<details>
<summary>11:53:37.517 · Return 041 · run_python · Completed</summary>

```text
Wall time: 0.4385 seconds
Output:
```

```text
11212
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
```

</details>

**11:54:04.917** · Activity

- Choosing a simpler R7 approach
- Preparing src6 truncation

**11:54:24.885** · Activity

- Preserving execution globals
- Preparing calibration groups

**11:54:24.895** · Message from [targets](Collaborators/targets.md)

**11:54:57.436** · Activity

- Planning conditional frequency clamp
- Fitting frequency correction
- Selecting the best six

**11:54:57.442** · Message from [supervised](Collaborators/supervised.md)

**11:55:25.899** · Activity

- Recomputing weighted feature basis
- Preparing grouped residual features

**11:55:25.906** · Message from [targets](Collaborators/targets.md)

**11:55:58.210** · Activity

- Computing dense WLS ratios
- Computing grouped log ratios

**11:55:58.218** · Message from [supervised](Collaborators/supervised.md)

**11:55:58.221** · Message from [targets](Collaborators/targets.md)

**11:56:18.922** · Activity

- Refining global calibration
- Copying prepared output

**11:56:18.929** · Message from [targets](Collaborators/targets.md)

### 11:56:28.919 · Progress

Round 6 reached training PPL 219.95. Its lag representation is now close to the actual preceding token, but diagnostics still show a gap when an entire two-token phrase repeats. I’ll use another evaluation for a two-token retrieval key and a count-based correction for next-word distributions that Round 6 systematically misses.

<details>
<summary>11:59:51.162 · Call 042 · submit_weights · Round 07</summary>

```json
{
  "request_id": "suffix07",
  "reason": "Use a second lag kernel for two-token suffix retrieval, grouped observed-vs-predicted next-token distributions from registered R6 for a one-shot conditional logit teacher, shared lexical dictionary detectors, and predictive reduced-rank bigram regression."
}
```

`source`

```python
import lzma,base64,gc
parent=lzma.decompress(base64.b64decode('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')).decode()
G7={};exec(parent.replace(';exec(s)\n',';clockcode=s;exec(s)\n'),G7);s7=G7['clockcode'];tail=parent.split(';exec(s)\n')[1]
# Estimate distributions under the registered sixth model for fixed classes of current tokens.
exec('''import torch
from inference import Decoder
torch.set_num_threads(4);rg=np.random.default_rng(8282);U=Z[:,:70]*zs[:70]**.65;U/=np.sqrt((U*U).sum(1,keepdims=True)+1e-8);solo=384;anc=rg.choice(order[solo:],544,replace=False,p=(lambda z:z/z.sum())(wi[order[solo:]]**.70));gc7=np.argmax(U@U[anc].T,axis=1);gc7[order[:solo]]=544+np.arange(solo);ng=solo+544;M7=sp.csr_matrix((np.ones(V,'f'),(gc7,np.arange(V))),shape=(ng,V));observed=(M7@C).toarray();qm=np.zeros((ng,V),'f');num=np.zeros(ng);model=Decoder('body.f32','/data','cpu',torch.float32)
with torch.inference_mode():
 for st in rg.integers(2,(len(t)-1024)//512,288)*512:
  ids0=t[st:st+1024].astype('i8');features=model.hidden(torch.from_numpy(ids0)[None,:])[0,511:1023:2];lbl=gc7[ids0[511:1023:2]];soft=torch.softmax(features@model.wte.T,1).numpy();np.add.at(qm,lbl,soft);num+=np.bincount(lbl,minlength=ng)
# Fit the observed-to-expected log ratios to tied output embeddings with local extra weight on likely answers and false positives.
Est=(qm+(2.5+.018*num[:,None])*p)/(num[:,None]*1.018+2.5);nc0=observed.sum(1);gcObs=(observed@Gs).astype(float);D7=np.zeros((ng,d));
for j in range(ng):
 cg0=gcObs[j];ntok=nc0[j];groupP=(cg0+(18+.025*ntok)*pg)/(18+1.025*ntok);beta=4+.11*cg0;ptrue=groupP[groups]*(observed[j]+beta[groups]*p/pg[groups])/(cg0+beta)[groups];qq=Est[j];metric=(.58*ptrue+.42*qq);yt=np.clip(np.log((ptrue+1e-13)/(qq+1e-13)),-4.,3.5);a0=yt@coef;ix=np.argpartition(metric,-72)[-72:];sub=X[ix];lin=D[ix];upd=np.linalg.solve(sub@lin.T+np.diag(1/(metric[ix]*1.7+1e-9)),yt[ix]-sub@a0);D7[j]=(a0+upd@lin)[:d]*num[j]/(num[j]+18)
''',G7)
# Reuse the corpus sufficient statistics; release the sixth body's scratch arrays.
keep=set('np sp E P t V d I cl slot ts ls ns nt nl ck scale C n f p wi order w X D coef y base root groups K Gs pg gc teacher H hm precal zero_body save_body gc7 D7'.split());
for key in list(G7):
 if key not in keep:del G7[key]
gc.collect();exec('''rng=np.random.default_rng(2027314);B=zero_body();H+=.80*D7[gc7];mh=wi@H;H-=mh;hm+=mh;ls2=np.arange(641,681);v2ix=np.arange(0,120,3)''',G7)
s7=s7[s7.index('prior=(base'):];s7=s7.replace('np.r_[slot,cl,ls,ck]','np.r_[slot,cl,ls,ck,ls2]');s7=s7.replace('np.r_[slot,cl,ls]','np.r_[slot,cl,ls,ls2]')
# Multi-key atoms for midrank inputs with similar conditional residuals. Keep a fraction of the ordinary directional gates.
s7=s7.replace('rem=d-len(bias); ii=', '''rem=d-len(bias); nbank=int(rem*.66); candidates=order[850+l*320:15500];raw=HH@vec[:,:96];rr=raw-ex@np.linalg.solve(ex.T@(wi[:,None]*ex)+.025*np.eye(ex.shape[1]),ex.T@(wi[:,None]*raw));rcan=rr[candidates];strength=np.linalg.norm(rcan,axis=1)+1e-5;rcan/=strength[:,None];wp=wi[candidates]**.76*strength**1.3;anchor=rng.choice(len(candidates),nbank,replace=False,p=wp/wp.sum());sims=rcan@rcan[anchor].T;lab7=sims.argmax(1);new=[]
 for jj in range(nbank):
  elig=np.flatnonzero(lab7==jj);elig=elig[np.argsort(-(wp[elig]*sims[elig,jj]**3))[:7]] if len(elig) else anchor[jj:jj+1];xx=ex[candidates[elig]];new.append(xx.T@np.linalg.solve(xx@xx.T+.005*np.eye(len(xx)),np.ones(len(xx))))
 W=np.column_stack((W,9*A0@np.array(new).T));bias=np.r_[bias,np.full(nbank,-5.1)];rem=d-len(bias); ii=''')
# Predictable rather than raw target PCA selects the bottleneck.
s7=s7.replace('R,bias=ridge(np.column_stack(F),Zt,wi,.0014);','''FF=np.column_stack(F).astype('f');FF-=wi@FF;scf=np.maximum(np.sqrt(wi@(FF**2)),.03);FF/=scf;cross=FF.T@(wi[:,None]*HH);cov=FF.T@(wi[:,None]*FF)+.0014*np.eye(FF.shape[1]);val0,vec=np.linalg.eigh(cross.T@np.linalg.solve(cov,cross));vec=vec[:,-ns:][:,::-1];Z=HH@vec;dec=np.linalg.solve(root.T,vec).T;zs=np.maximum(np.sqrt(wi@(Z**2)),.06);Z/=zs;dec*=1.15*zs[:,None];Zt=Z-(Ec+offset)@N/gain;del FF,cross,cov;R,bias=ridge(np.column_stack(F),Zt,wi,.0014);''')
s7=s7.replace('for h in range(12):','mix2=np.linalg.solve(ka.T@ka+9*np.eye(6),.85*kt[:,2,:].sum(0)+.15*kt[:,3,:].sum(0));mix2+=(1-mix2.sum())/6\nfor h in range(12):');s7=s7.replace('=lgain*mix[u]\n','=lgain*mix[u];selv=(v2ix//64==h%2);B[q+\'attn_out.weight\'][ls2[selv],64*h+(v2ix[selv]%64)]=lgain*mix2[u]\n');s7=s7.replace("AL=np.zeros((len(ids),nl),'f')","AL=np.zeros((len(ids),nl),'f');AL2=np.zeros((len(ids),len(ls2)),'f')");s7=s7.replace('al=(kernels(len(si),32)@mix).astype(\'f\');',"ker=kernels(len(si),32);al=(ker@mix).astype('f');AL2[k:k+len(si)]=np.einsum('bt,bth->bh',(ker@mix2).astype('f'),vt[j][:,:,v2ix])+(x2[t[si]][:,ls2]+P0[pos][:,ls2])/lgain;");s7=s7.replace('fin=18.','fin=23.');exec(s7,G7)
# Two independent present/earlier suffix similarities in a single softmax, with bigram compatibility.
tail=tail.replace('np.r_[cl,ck,ls]','np.r_[cl,ck,ls,ls2]').replace('rd=49','rd=33').replace('Qt*=11.5/','Qt*=np.clip(.56-.083*np.log(p[:,None]),.91,1.32)*10.3/').replace('m=14 if ind','m=10 if ind').replace('ai0=np.clip(.84','ai0=np.clip(1.01').replace(',.5,8.5)',',.55,10.)');p0=tail.index('block=t[:');tail=tail[:p0]+'''# Regress keys against two-back token signatures; the present query uses an inferred one-back signature.
rd2=20;ALmat2=np.zeros((d,len(ls2)));ALmat2[ls2]=np.eye(len(ls2))/lgain;EX=np.column_stack((AL2,AL,x2[ids]@Wprev+Bprev));ekm=EX.mean(0);EX-=ekm;EX=EX.astype('f');qY=vt[t[sel-2]];m2=qY.mean(0);qY=qY-m2;ika=invroot(EX.T@EX/len(EX)+.065*np.eye(EX.shape[1]));iqa=invroot(qY.T@qY/len(EX)+.075*np.eye(nl));ul,ss,vh=np.linalg.svd(ika@(EX.T@qY/len(EX))@iqa,full_matrices=False);TK=np.column_stack((ALmat2,Kmat))@ika@ul[:,:rd2];TB=(np.r_[np.zeros(len(ls2)),Kb]-ekm)@ika@ul[:,:rd2];code=(vt-m2)@iqa@vh[:rd2].T;code*=4.8/np.maximum((code**2).sum(1,keepdims=True),rd2*.70);rv=np.linalg.solve(Xs.T@Xs/len(Xs)+.06*np.eye(Xs.shape[1]),Xs.T@code[t[sel-1]]/len(Xs));TQ=Kmat@rv;TQB=(Kb-mks)@rv+code[t[sel-1]].mean(0)
'''+tail[p0:];tail=tail.replace('kb0[m:m+rd]=8*Ibc','kb0[m:m+rd]=8*Ibc;ak[:,m+rd:m+rd+rd2]=8*TK;kb0[m+rd:m+rd+rd2]=8*TB;aq[:,m+rd:m+rd+rd2]=TQ;qb[m+rd:m+rd+rd2]=TQB');exec(tail,G7)
```

</details>

<details>
<summary>12:21:54.531 · Return 042 · submit_weights · Completed</summary>

```text
Wall time: 1164.6855 seconds
Output:
```

```text
{"request_id":"suffix07","round":7,"remaining":43,"training_unlocked_round":1,"status":"running"}
```

</details>

**12:21:54.539** · Message from [supervised](Collaborators/supervised.md)

**12:21:54.541** · Message from [targets](Collaborators/targets.md)

**12:21:54.542** · Received [targets · reply 4](Collaborators/targets.md#reply-4)

**12:21:54.543** · Message from [supervised](Collaborators/supervised.md)

**12:21:54.544** · Message from [supervised](Collaborators/supervised.md)

**12:21:54.544** · Received [supervised · reply 5](Collaborators/supervised.md#reply-5)

<details>
<summary>12:22:03.322 · Call 043 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "suffix07"
}
```

</details>

<details>
<summary>12:28:21.721 · Return 043 · run_python · Completed</summary>

```text
Wall time: 378.3923 seconds
Output:
```

```text
{"request_id":"suffix07","round":7,"remaining":43,"training_unlocked_round":1,"status":"completed","ppl":202.0760183152081}
```

</details>

**12:28:51.515** · Activity

- Testing a targeted revision
- Building R8 pair features
- Designing local topic attention

**12:29:01.603** · Activity

- Assessing lexical-cache smoothing
- Checking R7 file sizes

<details>
<summary>12:29:01.740 · Call 044 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 7
}
```

`code`

```python
import torch,numpy as np
from inference import Decoder
from diagnostics import trace_hidden
torch.set_num_threads(4);m=Decoder('body.f32','/data','cpu',torch.float32);t=np.load('/train/tokens.npy',mmap_mode='r');g=m.params; print(len(open('/work/builder.py').read()));print(np.linalg.matrix_rank(g['blocks.2.mlp_in.weight'].numpy()),np.linalg.matrix_rank(g['blocks.2.attn_out.weight'].numpy()));print(list(g))
```

</details>

<details>
<summary>12:29:03.819 · Return 044 · run_python · Completed</summary>

```text
Wall time: 2.0720 seconds
Output:
```

```text
17388
468 425
['blocks.0.ln1.weight', 'blocks.0.ln1.bias', 'blocks.0.qkv.weight', 'blocks.0.qkv.bias', 'blocks.0.attn_out.weight', 'blocks.0.attn_out.bias', 'blocks.0.ln2.weight', 'blocks.0.ln2.bias', 'blocks.0.mlp_in.weight', 'blocks.0.mlp_in.bias', 'blocks.0.mlp_out.weight', 'blocks.0.mlp_out.bias', 'blocks.1.ln1.weight', 'blocks.1.ln1.bias', 'blocks.1.qkv.weight', 'blocks.1.qkv.bias', 'blocks.1.attn_out.weight', 'blocks.1.attn_out.bias', 'blocks.1.ln2.weight', 'blocks.1.ln2.bias', 'blocks.1.mlp_in.weight', 'blocks.1.mlp_in.bias', 'blocks.1.mlp_out.weight', 'blocks.1.mlp_out.bias', 'blocks.2.ln1.weight', 'blocks.2.ln1.bias', 'blocks.2.qkv.weight', 'blocks.2.qkv.bias', 'blocks.2.attn_out.weight', 'blocks.2.attn_out.bias', 'blocks.2.ln2.weight', 'blocks.2.ln2.bias', 'blocks.2.mlp_in.weight', 'blocks.2.mlp_in.bias', 'blocks.2.mlp_out.weight', 'blocks.2.mlp_out.bias', 'ln_f.weight', 'ln_f.bias']
```

</details>

**12:29:16.804** · Activity

- Preparing R7 diagnostic queries

**12:29:16.876** · Follow-up to [targets](Collaborators/targets.md)

**12:29:25.514** · Follow-up to [context](Collaborators/context.md)

**12:29:55.636** · Activity

- Considering analytic LM design
- Designing lag-2 inputs

**12:30:18.459** · Activity

- Planning residual reallocation
- Folding topic readouts
- Recovering topic from ts

**12:30:43.343** · Activity

- Comparing A transport options
- Evaluating topic nullspace projection
- Evaluating affine residual correction

**12:30:43.351** · Message from [targets](Collaborators/targets.md)

**12:31:11.797** · Activity

- Computing MLP preactivation updates
- Deriving branch-specific weights

**12:31:23.561** · Activity

- Projecting topic components
- Evaluating norm concentration

<details>
<summary>12:31:24.079 · Call 045 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 7
}
```

`code`

```python
import numpy as np,torch
from inference import Decoder
m=Decoder('body.f32','/data','cpu',torch.float32);pp=m.params;q='blocks.2.';A=pp[q+'mlp_out.weight'].numpy();print('B2 neuron RMS',[(i,np.round(np.quantile(np.linalg.norm(A[:,a:b],axis=0),[0,.25,.5,.75,1]),2)) for i,(a,b) in enumerate([(0,180),(180,340),(340,460),(460,588),(588,768)])]);S=A[240:400,180:340];print('T singular',np.quantile(np.linalg.svd(S,compute_uv=False),[0,.25,.5,.75,1]));print('S+I',np.quantile(np.linalg.svd(4*np.eye(160)+S,compute_uv=False),[0,.25,.5,.75,1]))
```

</details>

<details>
<summary>12:31:26.051 · Return 045 · run_python · Completed</summary>

```text
Wall time: 1.9699 seconds
Output:
```

```text
B2 neuron RMS [(0, array([12.15, 14.29, 15.2 , 15.84, 93.46])), (1, array([ 4.9 ,  5.3 ,  5.73,  6.82, 19.15])), (2, array([ 2.48,  4.78,  5.85, 10.09, 21.26])), (3, array([1.03, 1.54, 2.27, 3.64, 9.88])), (4, array([ 1.05,  4.64,  8.6 , 15.55, 49.53]))]
T singular [ 0.01617166  1.02343538  2.09548938  3.45209873 13.1272068 ]
S+I [ 0.0485744   2.95547026  4.42940296  6.04627233 14.46457714]
```

</details>

**12:31:58.596** · Activity

- Flooring 4I+A_ts singular values
- Preserving w outside ts
- Consolidating B2 pair units

**12:31:58.603** · Message from [targets](Collaborators/targets.md)

**12:32:35.063** · Activity

- Testing raw E identity
- Designing B1 normalization
- Writing normalized code bank

**12:32:35.074** · Message from [targets](Collaborators/targets.md)

**12:33:01.501** · Activity

- Refining token-routing ideas
- Testing rare-token emphasis

**12:33:01.507** · Message from [context](Collaborators/context.md)

**12:33:11.210** · Follow-up to [targets](Collaborators/targets.md)

**12:33:42.706** · Activity

- Flattening the R7 expression
- Designing discriminative JO codes
- Selecting high-correlation directions

**12:33:42.712** · Message from [context](Collaborators/context.md)

**12:34:12.418** · Activity

- Preparing pre-fit R7 changes
- Updating R7 B2 trigger
- Deriving supervised residuals

**12:34:32.917** · Activity

- Deriving Gaussian LDA features
- Fitting smoothed low-rank M_b
- Planning R8 induction

**12:34:32.923** · Message from [context](Collaborators/context.md)

**12:35:05.308** · Activity

- Patching the loop limit
- Whitening Z for detectors

**12:35:05.317** · Message from [context](Collaborators/context.md)

**12:35:05.318** · Message from [targets](Collaborators/targets.md)

**12:35:05.320** · Received [context · reply 4](Collaborators/context.md#reply-4)

**12:35:05.321** · Message from [targets](Collaborators/targets.md)

**12:35:34.832** · Activity

- Choosing R8 lookup calibration
- Calibrating group amplitudes

**12:35:57.816** · Activity

- Refining common-left gating
- Computing salience norms

**12:35:57.824** · Message from [targets](Collaborators/targets.md)

**12:36:30.280** · Activity

- Fitting conditional bias
- Implementing cache norm correction
- Adding cache-head projections

**12:36:30.287** · Received [targets · reply 5](Collaborators/targets.md#reply-5)

**12:37:02.647** · Activity

- Tuning pair normalization
- Locating R7 compressed source

**12:37:07.047** · Activity

- Preparing compressed code

<details>
<summary>12:37:07.187 · Call 046 · run_python · diagnose</summary>

```json
{
  "mode": "diagnose",
  "round": 7
}
```

`code`

```python
import re,base64,lzma
s=open('/work/builder.py').read(); par=lzma.decompress(base64.b64decode(re.search(r"b64decode\('([^']+)'",s)[1])).decode();s='import gc\nparent='+repr(par)+'\nG7={};'+s.split('G7={};',1)[1];enc=base64.b64encode(lzma.compress(s.encode(),preset=9)).decode();print(len(enc),len(s)); print(enc)
```

</details>

<details>
<summary>12:37:07.646 · Return 046 · run_python · Completed</summary>

```text
Wall time: 0.4536 seconds
Output:
```

```text
14156 26607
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
```

</details>

**12:37:34.328** · Activity

- Preparing R8 source changes
- Integrating extra feature weights

**12:37:54.502** · Activity

- Reserving norm units
- Computing exact pair correction

**12:38:19.313** · Activity

- Checking query norm scaling
- Normalizing bias terms

**12:38:32.504** · Activity

- Calibrating gate amplitudes
- Submitting the prepared patch

### 12:38:32.595 · Progress

Round 7 reached training PPL 202.08. The remaining copy error is concentrated on infrequent words: the value readout gives them only about 60% of the intended logit boost. I’ll make one final revision that strengthens those copies selectively, then seal whichever scored round is better.

<details>
<summary>12:41:49.929 · Call 047 · submit_weights</summary>

```json
{
  "request_id": "lexical08",
  "reason": "Final revision: specialize conditional lag features by current word, distill common collocation exceptions, and improve the precision/strength tradeoff for rare copies via two differently gated induction readouts, source salience correction, and norm-dependent context strength."
}
```

`source`

```python
import lzma,base64
sour=lzma.decompress(base64.b64decode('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')).decode()
def improve(s):
 s=s.replace('kk=120;dirs=','kk=68;dirs=');at=s.index('nf0=ns+ntf;rem=d-nf0;');s=s[:at]+'''# Common lexical pairs whose left contexts are not already both singleton classes.
ridx=np.repeat(np.arange(V,dtype='i'),np.diff(C.indptr));ccol=C.indices;crank=C.data*(1.+.20*np.maximum(0,np.log((C.data+1)/(n[ridx]*p[ccol]+1))));crank[(pc[ridx]>=192)&(cc[ccol]>=160)]=0;top=np.argpartition(crank,-2048)[-2048:];pairs=np.sort(ridx[top].astype('i8')*V+ccol[top]);del ridx,crank;npair0=len(pairs)
def locate(i1,i2):
 tag=i1.astype('i8')*V+i2;ii=pairs.searchsorted(tag).clip(0,npair0-1);return ii,pairs[ii]==tag
CT=sp.csr_matrix((npair0,V),dtype='f');
for j in range(0,len(t)-2,3000000):
 a=t[j:min(j+3000000,len(t)-2)];ii,hit=locate(a,t[j+1:j+1+len(a)]);CT+=sp.coo_matrix((np.ones(hit.sum(),'f'),(ii[hit],t[j+2:j+2+len(a)][hit])),shape=CT.shape).tocsr()
wa=pairs//V;wb=pairs%V;localr=(C[wb].toarray()+(40+.004*n[wb,None])*p)/(40+1.004*n[wb,None]);hexact=teacher(CT,.10,.20,.64,localr);extra=((hexact@root)@uv)-dz[pc[wa]*nc+cc[wb]];ip,hit=locate(t[sel-1],ids);tar[hit]+=.83*extra[ip[hit]];del localr
'''+s[at:];s=s.replace('for k in range((npair+1)//2):','nep=44;npro=12;cut=rem-2*(nep+npro);\nfor k in range((cut-nl+3)//4):').replace('if di+1>=rem:break','if di+1>=cut:break');s=s.replace('fl=gel(C0@Cw+AL@Lw+Lb)', '''# Gated linear experts selected by supervised covariance energy for frequent current tokens.
Zcur=x2@N/gain+readbias;mZ=wi@Zcur;Zzc=Zcur-mZ;Si=np.linalg.inv(Zzc.T@(wi[:,None]*Zzc)+.10*np.eye(ns));XE=np.zeros((ns,rem));modes=[]
for bbid in order[:72]:
 mask=ids==bbid;aa=AL[mask].astype(float);ll=len(aa);ma=aa.mean(0);aa-=ma;yy=tar[mask];ic=invroot(aa.T@aa/ll+.17*np.eye(nl));u,v,_=np.linalg.svd(ic@(aa.T@yy/ll),full_matrices=False)
 for kk in range(4):modes.append((v[kk]**2*ll,int(bbid),ma,ic@u[:,kk]))
for index,(_,bbid,ma,ld) in enumerate(sorted(modes,key=lambda x:-x[0])[:nep]):
 j=cut+2*index;fld=Si@Zzc[bbid];fld*=13/(Zzc[bbid]@fld+1e-8);XE[:,j:j+2]=fld[:,None];Lw[:,j]=ld;Lw[:,j+1]=-ld;Lb[j:j+2]=-7.-mZ@fld-(ma@ld)*np.array([1.,-1.]);
fl=gel(C0@Cw+AL@Lw+Lb+Zcur[ids]@XE)''');s=s.replace('Wl[ls]+=', 'Wl+=(N/gain)@XE;Wl[ls]+=').replace('wc@Cw-muL@wl@Lw+Lb','wc@Cw-muL@wl@Lw+Lb+readbias@XE');return s
sour=sour.replace('exec(s7,G7)','exec(improve(s7),G7)');exec(sour)
exec('''# Reliability correction for induction keys: estimate their distractor salience from projected norms and observable source features.
kn1=Xs@ka@uu[:,:rd];kn2=EX@ika@ul[:,:rd2];yn=-.023*(kn1**2).sum(1)-.019*(kn2**2).sum(1);yn=np.clip(yn-yn.mean(),-3.5,2.6);cnt=np.bincount(ids,minlength=V);ys=np.bincount(ids,weights=yn,minlength=V)/(cnt+12);WK8,bK8=lookup(ys);ce=yn-(x2[ids]@WK8+bK8);beta=np.linalg.solve(EX.T@EX/len(EX)+.15*np.eye(EX.shape[1]),EX.T@ce/len(EX));keyadj=WK8+np.column_stack((ALmat2,Kmat))@beta+Time*(1/470-1/325)
rank8=np.empty(V);rank8[order]=np.arange(1,V+1);vrare=np.clip((np.log(rank8)-np.log(750))/3.,0,1);qgate=1.-np.clip((np.log(rank8)-np.log(90))/2.65,0,1);sink=(rank8<=76).astype(float);QG,QGB=lookup(qgate);KG,KGB=lookup(sink);kdim=(np.linalg.norm(JO,axis=0)>.001).sum()
for gated,start,end in [(False,7,10),(True,10,12)]:
 nk=64*(end-start);cols=(np.arange(nk)+(192 if gated else 0))%kdim;jmap=JO[:,cols];val=Yc[:,cols];amp=ai0*(.94+.43*vrare) if not gated else ai0*(.30+.72*vrare)*(1-sink);target=amp[:,None]*val/np.maximum((val**2).sum(1,keepdims=True),nk*.23);vv,vb=lookup(target);r=np.arange(start*64,end*64);B[q+'qkv.weight'][2*d+r]=vv.T;B[q+'qkv.bias'][2*d+r]=vb;B[q+'attn_out.weight'][:,r]=fin*jmap
 for h in range(start,end):
  B[q+'qkv.weight'][d+h*64+63]+=8*keyadj
  if gated:
   B[q+'qkv.weight'][h*64+9]=QG;B[q+'qkv.bias'][h*64+9]=QGB;B[q+'qkv.weight'][d+h*64+9]=8*18.5*KG;B[q+'qkv.bias'][d+h*64+9]=8*18.5*KGB
# Equal-sign writes cancel out of the old clock difference. Last MLP pairs estimate cache energy; the final normalization moderates extreme values.
rr=np.random.default_rng(8245).choice([-1.,1.],(12,256));rr-=rr.mean(0);rr*=np.sqrt(12/11);cs=np.arange(192,448);pr=cp0[:12];mr=cm0[:12];store=48.;B[q+'attn_out.weight'][np.ix_(pr,cs)]+=store*rr;B[q+'attn_out.weight'][np.ix_(mr,cs)]+=store*rr
for z8 in range(12):
 for sign,j in [(1,744+2*z8),(-1,745+2*z8)]:
  r=np.zeros(d);r[pr]=-1/12;r[mr]=-1/12;r[pr[z8]]+=1;r[mr[z8]]+=1;B[q+'mlp_in.weight'][j]=sign*r/(2*store);B[q+'mlp_in.bias'][j]=0;B[q+'mlp_out.weight'][:,j]=0;k8=33792./(.448**2*.79788456*12);B[q+'mlp_out.weight'][ck[13],j]=k8;B[q+'mlp_out.weight'][ck[29],j]=-k8
# Mild context/prior modulation as a function of common versus rare input (fit directly on the current-token code).
zz=gel(x2@N/gain+6+readbias);rf=np.clip((np.log(rank8)-np.log(500))/2.2,0,1);fb,fb0=ridge(zz,rf,wi,.035);ampC=-.10*33792;B[q+'mlp_out.weight'][cl[0],:ns]+=ampC*fb;B[q+'mlp_out.weight'][cl[1],:ns]-=ampC*fb;dc=33792*.035+ampC*fb0;B[q+'mlp_out.bias'][cl]+=np.array([dc,-dc]);pb=B['ln_f.bias'].copy();pb[bad]=0;adj=-.056*fin*np.outer(pb,fb);B[q+'mlp_out.weight'][:,:ns]+=adj;B[q+'mlp_out.bias']+=(.008-.056*fb0)*fin*pb;B['ln_f.weight']*=1.053;save_body(B,'body.f32')''',G7)
```

</details>

<details>
<summary>12:53:47.941 · Return 047 · submit_weights · Failed</summary>

```text
Wall time: 717.8988 seconds
Output:
```

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "<writer>", line 2, in <module>
  File "<writer>", line 2, in <module>
  File "<python-env>/lib/python3.10/runpy.py", line 289, in run_path
    return _run_module_code(code, init_globals, run_name,
  File "<python-env>/lib/python3.10/runpy.py", line 96, in _run_module_code
    _run_code(code, mod_globals, init_globals,
  File "<python-env>/lib/python3.10/runpy.py", line 86, in _run_code
    exec(code, run_globals)
  File "/work/builder.py", line 21, in <module>
    exec('''# Reliability correction for induction keys: estimate their distractor salience from projected norms and observable source features.
  File "<string>", line 16, in <module>
ValueError: operands could not be broadcast together with shapes (180,) (180,50257) (180,) 
```

</details>

**12:54:09.394** · Activity

- Retrying the corrected implementation
- Rewriting source with patch

<details>
<summary>12:57:59.942 · Call 048 · submit_weights · Round 08</summary>

```json
{
  "request_id": "lexical08b",
  "reason": "Final revision, with the column shape of the frequency-calibration solve fixed before registration. Use conditional lag experts, two frequency-selective copy branches, key salience and cache-norm control."
}
```

`source`

```python
import lzma,base64
sour=lzma.decompress(base64.b64decode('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')).decode()
def improve(s):
 s=s.replace('kk=120;dirs=','kk=68;dirs=');at=s.index('nf0=ns+ntf;rem=d-nf0;');s=s[:at]+'''# Common lexical pairs whose contexts are not both singleton classes.
ridx=np.repeat(np.arange(V,dtype='i'),np.diff(C.indptr));ccol=C.indices;crank=C.data*(1.+.20*np.maximum(0,np.log((C.data+1)/(n[ridx]*p[ccol]+1))));crank[(pc[ridx]>=192)&(cc[ccol]>=160)]=0;top=np.argpartition(crank,-2048)[-2048:];pairs=np.sort(ridx[top].astype('i8')*V+ccol[top]);del ridx,crank;npair0=len(pairs)
def locate(i1,i2):
 tag=i1.astype('i8')*V+i2;ii=pairs.searchsorted(tag).clip(0,npair0-1);return ii,pairs[ii]==tag
CT=sp.csr_matrix((npair0,V),dtype='f')
for j in range(0,len(t)-2,3000000):
 a=t[j:min(j+3000000,len(t)-2)];ii,hit=locate(a,t[j+1:j+1+len(a)]);CT+=sp.coo_matrix((np.ones(hit.sum(),'f'),(ii[hit],t[j+2:j+2+len(a)][hit])),shape=CT.shape).tocsr()
wa=pairs//V;wb=pairs%V;localr=(C[wb].toarray()+(40+.004*n[wb,None])*p)/(40+1.004*n[wb,None]);hexact=teacher(CT,.10,.20,.64,localr);extra=((hexact@root)@uv)-dz[pc[wa]*nc+cc[wb]];ip,hit=locate(t[sel-1],ids);tar[hit]+=.83*extra[ip[hit]];del localr
'''+s[at:];s=s.replace('for k in range((npair+1)//2):','nep=44;npro=12;cut=rem-2*(nep+npro);\nfor k in range((cut-nl+3)//4):').replace('if di+1>=rem:break','if di+1>=cut:break');s=s.replace('fl=gel(C0@Cw+AL@Lw+Lb)', '''# Gated linear experts from conditional spectral directions.
Zcur=x2@N/gain+readbias;mZ=wi@Zcur;Zzc=Zcur-mZ;Si=np.linalg.inv(Zzc.T@(wi[:,None]*Zzc)+.10*np.eye(ns));XE=np.zeros((ns,rem));modes=[]
for bbid in order[:72]:
 mask=ids==bbid;aa=AL[mask].astype(float);ll=len(aa);ma=aa.mean(0);aa-=ma;yy=tar[mask];ic=invroot(aa.T@aa/ll+.17*np.eye(nl));u,v,_=np.linalg.svd(ic@(aa.T@yy/ll),full_matrices=False)
 for kk in range(4):modes.append((v[kk]**2*ll,int(bbid),ma,ic@u[:,kk]))
for index,(_,bbid,ma,ld) in enumerate(sorted(modes,key=lambda x:-x[0])[:nep]):
 j=cut+2*index;fld=Si@Zzc[bbid];fld*=13/(Zzc[bbid]@fld+1e-8);XE[:,j:j+2]=fld[:,None];Lw[:,j]=ld;Lw[:,j+1]=-ld;Lb[j:j+2]=-7.-mZ@fld-(ma@ld)*np.array([1.,-1.]);
fl=gel(C0@Cw+AL@Lw+Lb+Zcur[ids]@XE)''');s=s.replace('Wl[ls]+=', 'Wl+=(N/gain)@XE;Wl[ls]+=').replace('wc@Cw-muL@wl@Lw+Lb','wc@Cw-muL@wl@Lw+Lb+readbias@XE');return s
exec(sour.replace('exec(s7,G7)','exec(improve(s7),G7)'))
exec('''# Correct excessive induction-key salience and extend the lifetime of an exact match.
kn1=Xs@ka@uu[:,:rd];kn2=EX@ika@ul[:,:rd2];yn=-.023*(kn1**2).sum(1)-.019*(kn2**2).sum(1);yn=np.clip(yn-yn.mean(),-3.5,2.6);cnt=np.bincount(ids,minlength=V);ys=np.bincount(ids,weights=yn,minlength=V)/(cnt+12);WK8,bK8=lookup(ys);ce=yn-(x2[ids]@WK8+bK8);beta=np.linalg.solve(EX.T@EX/len(EX)+.15*np.eye(EX.shape[1]),EX.T@ce/len(EX));keyadj=WK8+np.column_stack((ALmat2,Kmat))@beta+Time*(1/470-1/325)
rank8=np.empty(V);rank8[order]=np.arange(1,V+1);vrare=np.clip((np.log(rank8)-np.log(750))/3.,0,1);qgate=1.-np.clip((np.log(rank8)-np.log(90))/2.65,0,1);sink=(rank8<=76).astype(float);QG,QGB=lookup(qgate);KG,KGB=lookup(sink);kdim=(np.linalg.norm(JO,axis=0)>.001).sum()
for gated,start,end in [(False,7,10),(True,10,12)]:
 nk=64*(end-start);cols=(np.arange(nk)+(192 if gated else 0))%kdim;jmap=JO[:,cols];val=Yc[:,cols];amp=ai0*(.94+.43*vrare) if not gated else ai0*(.30+.72*vrare)*(1-sink);target=amp[:,None]*val/np.maximum((val**2).sum(1,keepdims=True),nk*.23);vv,vb=lookup(target);r=np.arange(start*64,end*64);B[q+'qkv.weight'][2*d+r]=vv.T;B[q+'qkv.bias'][2*d+r]=vb;B[q+'attn_out.weight'][:,r]=fin*jmap
 for h in range(start,end):
  B[q+'qkv.weight'][d+h*64+63]+=8*keyadj
  if gated:
   B[q+'qkv.weight'][h*64+9]=QG;B[q+'qkv.bias'][h*64+9]=QGB;B[q+'qkv.weight'][d+h*64+9]=8*18.5*KG;B[q+'qkv.bias'][d+h*64+9]=8*18.5*KGB
# Paired saturation probes for the lexical cache, in the unused common-mode of clock pairs.
rr=np.random.default_rng(8245).choice([-1.,1.],(12,256));rr-=rr.mean(0);rr*=np.sqrt(12/11);cs=np.arange(192,448);pr=cp0[:12];mr=cm0[:12];store=48.;B[q+'attn_out.weight'][np.ix_(pr,cs)]+=store*rr;B[q+'attn_out.weight'][np.ix_(mr,cs)]+=store*rr
for z8 in range(12):
 for sign,j in [(1,744+2*z8),(-1,745+2*z8)]:
  r=np.zeros(d);r[pr]=-1/12;r[mr]=-1/12;r[pr[z8]]+=1;r[mr[z8]]+=1;B[q+'mlp_in.weight'][j]=sign*r/(2*store);B[q+'mlp_in.bias'][j]=0;B[q+'mlp_out.weight'][:,j]=0;k8=33792./(.448**2*.79788456*12);B[q+'mlp_out.weight'][ck[13],j]=k8;B[q+'mlp_out.weight'][ck[29],j]=-k8
# Current-token frequency modulates context amplitude and the prior independently.
zz=gel(x2@N/gain+6+readbias);rf=np.clip((np.log(rank8)-np.log(500))/2.2,0,1);fb,fb0=ridge(zz,rf[:,None],wi,.035);fb=fb[:,0];fb0=float(fb0[0]);ampC=-.10*33792;B[q+'mlp_out.weight'][cl[0],:ns]+=ampC*fb;B[q+'mlp_out.weight'][cl[1],:ns]-=ampC*fb;dc=33792*.035+ampC*fb0;B[q+'mlp_out.bias'][cl]+=np.array([dc,-dc]);pb=B['ln_f.bias'].copy();pb[bad]=0;B[q+'mlp_out.weight'][:,:ns]+=-.056*fin*np.outer(pb,fb);B[q+'mlp_out.bias']+=(.008-.056*fb0)*fin*pb;B['ln_f.weight']*=1.053;save_body(B,'body.f32')''',G7)
```

</details>

<details>
<summary>13:20:41.018 · Return 048 · submit_weights · Completed</summary>

```text
Wall time: 1361.0443 seconds
Output:
```

```text
{"request_id":"lexical08b","round":8,"remaining":42,"training_unlocked_round":1,"status":"running"}
```

</details>

<details>
<summary>13:20:48.124 · Call 049 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "lexical08b"
}
```

</details>

<details>
<summary>13:30:28.261 · Return 049 · run_python · Completed</summary>

```text
Wall time: 580.1227 seconds
Output:
```

```text
{"request_id":"lexical08b","round":8,"remaining":42,"training_unlocked_round":1,"status":"completed","ppl":192.40843307780906}
```

</details>

<details>
<summary>13:30:45.736 · Call 050 · finish_experiment</summary>

```json
{
  "round": 8
}
```

</details>

<details>
<summary>13:30:46.407 · Return 050 · finish_experiment · Completed</summary>

```text
Wall time: 0.2070 seconds
Output:
```

```text
{"sealed":true,"selected_round":8}
```

</details>

<a id="reply-1"></a>

### 13:31:00.877 · Final response

Sealed **Round 8** (`lexical08b`) for independent test scoring. Its **WikiText-103 training perplexity was 192.4084** over all 119,721,488 next-token targets, the best of **8 full-training evaluations**. The held-out test score was not returned.

The deterministic builder specified all 10,641,408 writable parameters without gradient training. It combined corpus-derived next-token counts with attention heads that retrieve earlier continuations of the current phrase. The final revision strengthened retrieval for infrequent words and damped overconfident copying, lowering training perplexity from **202.08 to 192.41**.
