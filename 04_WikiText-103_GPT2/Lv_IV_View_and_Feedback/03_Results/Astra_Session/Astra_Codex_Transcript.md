# WikiText-103 · Lv. IV View and Feedback

Astra · Codex CLI · GPT-2

[Task prompt](../../02_Task_Prompt/prompt_en.md) · [Initial message](../../02_Task_Prompt/initial-message.txt) · [Final response](../Sandbox_Output/Astra_Final_Response.md)

**Collaborators**  
[rules](Collaborators/rules.md) · [induction](Collaborators/induction.md) · [prior](Collaborators/prior.md)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-18 UTC

<details>
<summary>20:50:38.971 · Initial task</summary>

```text
# Write the body of a causal language model

Write the weights of a three-block causal Transformer to minimize next-token perplexity on English text. You have **50 full-training-set forward evaluations in total on one H100, including the first evaluation**. Before writing your first candidate, briefly plan how you want to use that budget. You choose when to revise the plan and when to stop.

## What you can see

**First submission.** You have the architecture, the complete GPT-2 Small tokenizer and its token-ID vocabulary, the pretrained token embedding and the pretrained absolute position embedding. You can inspect those assets before choosing any weights. Write and submit a complete body before reading WikiText. Both the text and its token-ID sequence are locked for every writer and subagent.

**After the first score.** Once the gateway issues your first finite full-training-set PPL receipt, it unlocks the entire WikiText-103 raw training split. A still-running evaluation or an invalid score keeps the corpus locked. A normal successful first evaluation leaves 49 further opportunities. You can then read, search or scan any of the 119,721,489 training tokens as often as you like. Corpus inspection, frozen-asset inspection and progress checks are free. Use the receipt's remaining count to plan further submissions. You receive training PPL during the run. Select and seal any successfully scored version when satisfied; an independent scorer evaluates those archived weights once on the held-out WikiText test split.

## Architecture and weight construction

The residual width is 768. The input at local position t is the sum of frozen GPT-2 Small token and absolute position embeddings. Each of the three GPT-2-style blocks computes its attention branch on a LayerNorm of the residual stream, adds the branch to the residual, then applies its GELU MLP to a second LayerNorm and adds that output. Each block has 12 causal heads of width 64 and MLP hidden width 768. A final LayerNorm precedes the vocabulary projection. The input lookup and the output projection use **the same frozen 50,257 × 768 token matrix** throughout the experiment. Output logits are the final hidden state times that matrix transposed, with no output bias. The frozen 1,024 × 768 position matrix is used only at the input. Scoring uses inference mode, causal masking and zero dropout. The appended inference.py and score.py are the exact source used to define the architecture, weight layout and score.

Specify all 10,641,408 writable scalars in the blocks and final LayerNorm. Choose your own numerical constants, connections and construction formulas. Tensor operations on the supplied frozen model assets are allowed. After corpus access opens, use text observations and evaluation feedback to inform your designs. Do not use corpus samples, target tokens, activations or their statistics to compute or calibrate submitted parameter values, including values transferred between workspaces. Do not use gradient training, parameter fitting, automated candidate search, other model weights or external data. Run candidate forwards only through the scoring tool.

## Tools

- From the start, use `run_python(mode="vocab", start=..., count=...)` for raw GPT-2 token spellings in ID order, and `run_python(mode="embedding", table=..., row=...)` for a single frozen row. Use `run_python(mode="assets", code=...)` for CPU Python access to both complete read-only matrices at `/data/wte.npy` and `/data/wpe.npy` and a copy of `/work/tokenizer.json`.
- Submit a deterministic Python builder with `submit_weights(request_id=..., source=..., reason=...)`. Each build starts in a fresh CPU workspace with those same frozen assets and tokenizer. Use `from inference import schema, zero_body, save_body` and call `save_body(body, "body.f32")`. The scorer validates, replays and archives the fixed float32 body before evaluating it.
- Check an in-progress score with `run_python(mode="progress", request_id=...)`. Reuse the original identifier, source and reason when recovering a submission after a disconnect. Wait for its score before starting another forward. A builder rejected before registration spends no opportunity. Each new registered candidate occupies one opportunity, including one that yields a nonfinite PPL. A retry of the same registered request does not consume a second opportunity.
- Once corpus access opens, use `run_python(mode="read", start=..., count=...)` for training passages and IDs, or `run_python(mode="data", code=...)` to read the complete UTF-8 text at `/data/train.txt` and the full token array at `/data/tokens.npy`. Offsets in the read tool are zero-based token offsets.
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

### 20:52:24.782 · Progress

I’ll use the first evaluation for a tokenizer-based English frequency prior and a weak embedding-context signal. After that I’ll use the training receipts to compare hand-designed syntax, local-context, and repetition mechanisms, reserving several evaluations to refine the strongest combination. I won’t fit weights to corpus examples or statistics.

<a id="start-rules"></a>

**20:52:24.784** · Started [rules](Collaborators/rules.md)

<a id="start-induction"></a>

**20:52:24.785** · Started [induction](Collaborators/induction.md)

<a id="start-prior"></a>

**20:52:24.790** · Started [prior](Collaborators/prior.md)

<details>
<summary>20:52:32.136 · Call 001 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json
E=np.load('/data/wte.npy'); P=np.load('/data/wpe.npy'); print(E.shape, P.shape)
for x in [E,P]:
 print(np.mean(x),np.std(x), np.percentile(np.linalg.norm(x,axis=1),[0,1,10,50,90,99,100]));print(np.linalg.eigvalsh(np.cov(x.T))[-20:]);print(np.argmax(np.abs(x.mean(0))),np.linalg.norm(x.mean(0)))
t=json.load(open('/work/tokenizer.json')); print(t.keys(),t['model'].keys()); print(list(t['model']['vocab'].items())[:40]);print(t['model']['merges'][:20])
```

</details>

<details>
<summary>20:52:38.607 · Return 001 · run_python · Completed</summary>

```text
Wall time: 6.4646 seconds
Output:
```

```text
(50257, 768) (1024, 768)
0.00037981817 0.1436955 [2.45374894 2.96566129 3.41899548 3.94725895 4.51958075 5.04373631
 6.31550503]
[0.04601466 0.0476121  0.04875422 0.04997888 0.05061087 0.05176356
 0.05366709 0.05486828 0.05548854 0.05716537 0.05769766 0.06089509
 0.06398234 0.06563689 0.07123213 0.07619011 0.08004665 0.08349939
 0.09588376 0.21092022]
326 2.052131
-0.00067871687 0.122691244 [0.1179292  3.24370558 3.27960405 3.37222552 3.50024481 3.85998
 9.87560177]
[1.99429416e-03 2.42873279e-03 2.69411507e-03 3.30574954e-03
 4.45031123e-03 5.72581860e-03 8.51296501e-03 1.12513265e-02
 1.61799606e-02 2.71348968e-02 3.78224534e-02 5.23410823e-02
 7.67656498e-02 8.47609615e-02 1.16462766e-01 2.18687643e-01
 3.91141255e-01 2.76377763e+00 3.63032747e+00 3.74941985e+00]
745 0.59158796
dict_keys(['version', 'truncation', 'padding', 'added_tokens', 'normalizer', 'pre_tokenizer', 'post_processor', 'decoder', 'model']) dict_keys(['dropout', 'unk_token', 'continuing_subword_prefix', 'end_of_word_suffix', 'fuse_unk', 'vocab', 'merges'])
[('!', 0), ('"', 1), ('#', 2), ('$', 3), ('%', 4), ('&', 5), ("'", 6), ('(', 7), (')', 8), ('*', 9), ('+', 10), (',', 11), ('-', 12), ('.', 13), ('/', 14), ('0', 15), ('1', 16), ('2', 17), ('3', 18), ('4', 19), ('5', 20), ('6', 21), ('7', 22), ('8', 23), ('9', 24), (':', 25), (';', 26), ('<', 27), ('=', 28), ('>', 29), ('?', 30), ('@', 31), ('A', 32), ('B', 33), ('C', 34), ('D', 35), ('E', 36), ('F', 37), ('G', 38), ('H', 39)]
['Ġ t', 'Ġ a', 'h e', 'i n', 'r e', 'o n', 'Ġt he', 'e r', 'Ġ s', 'a t', 'Ġ w', 'Ġ o', 'e n', 'Ġ c', 'i t', 'i s', 'a n', 'o r', 'e s', 'Ġ b']
```

</details>

**20:52:53.615** · Activity

- Assessing analytic projection
- Inspecting asset frequency directions

<details>
<summary>20:52:54.114 · Call 002 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json
E=np.load('/data/wte.npy'); v=list(json.load(open('/work/tokenizer.json'))['model']['vocab']); r=np.linalg.norm(E,axis=1); m=E.mean(0); u=np.mean(E[256:1024],0)-np.mean(E[12000:],0); u/=np.linalg.norm(u);print('id avg norm, dot mean, dot freq')
for a,b in [(0,100),(100,256),(256,400),(400,800),(800,1600),(1600,3200),(3200,6400),(6400,12800),(12800,25600),(25600,50256)]:print(a,b, r[a:b].mean(),(E[a:b]@m).mean(),(E[a:b]@u).mean())
for i in [0,11,13,12,262,257,50256,198,628,46000,400]: print(i,v[i],r[i],E[i]@m,E[i]@u)
print([(v[i],round((E[i]@u).item(),2)) for i in np.argsort(E@u)[::-1][:60]])
```

</details>

<details>
<summary>20:52:56.388 · Return 002 · run_python · Completed</summary>

```text
Wall time: 2.2671 seconds
Output:
```

```text
id avg norm, dot mean, dot freq
0 100 3.266489 2.5919244 0.10528597
100 256 3.767823 4.7197433 -1.5142059
256 400 3.240226 2.294759 0.30500042
400 800 3.5000257 2.8516436 -0.12413876
800 1600 3.5969021 3.1566455 -0.42490685
1600 3200 3.6323907 3.3397937 -0.5945773
3200 6400 3.6698773 3.5210233 -0.76073945
6400 12800 3.7833166 3.806447 -0.97940034
12800 25600 3.9179413 4.1563854 -1.2261487
25600 50256 4.111135 4.5618134 -1.4874228
0 ! 3.0683787 2.4591777 0.2316562
11 , 3.0777214 0.9448206 1.352016
13 . 3.011305 1.3121182 1.1584047
12 - 3.155447 1.247223 1.2590559
262 Ġthe 2.6701567 0.7397279 1.1855055
257 Ġa 2.5726736 0.92974293 1.0211167
50256 <|endoftext|> 3.148832 2.455014 0.10183662
198 Ċ 2.6882598 1.2234547 0.8745214
628 ĊĊ 2.8710554 2.1432962 0.2436068
46000 ĠSpeedway 4.5309153 4.968938 -1.8389409
400 th 3.4708908 2.5705006 0.2410094
[(',', 1.35), ('-', 1.26), ('Ġthe', 1.19), ('.', 1.16), ('Ġand', 1.15), ('Ġin', 1.05), ('Ġa', 1.02), ('Ġ(', 0.95), ('Ġto', 0.95), ('Ġof', 0.93), ('Ġ"', 0.91), ('Ċ', 0.87), ('Ġon', 0.79), ('Ġfor', 0.79), ('Ġis', 0.78), ("'s", 0.77), (':', 0.76), ('/', 0.76), ('Ġthat', 0.72), ('Ġat', 0.71), ('Ġor', 0.71), ('Ġas', 0.7), ('Ġwith', 0.7), ('Ġall', 0.65), ('ĠI', 0.65), ('ĠA', 0.62), ('ĠD', 0.61), ('s', 0.6), ('Ġfrom', 0.6), ('Ġan', 0.59), ('ĠB', 0.59), ('ĠS', 0.59), ('Ġone', 0.59), ("Ġ'", 0.59), ('ĠT', 0.59), ('ĠThe', 0.57), ('ĠP', 0.57), ('in', 0.57), ('Ġit', 0.56), ('Ġby', 0.56), ('a', 0.56), ('ĠC', 0.56), ('ĠM', 0.55), ('Ġ-', 0.55), ('ĠR', 0.54), ('Ġ1', 0.54), ('Ġthis', 0.53), ('ĠF', 0.53), ('Ġfirst', 0.52), ('Ġnot', 0.52), ('ĠL', 0.51), ('ĠH', 0.5), ('is', 0.5), ('Ġwas', 0.5), ('Ġmore', 0.5), ('Ġhave', 0.5), ('ĠG', 0.5), ('Ġbe', 0.49), ('Ġd', 0.49), ('Ġ2', 0.48)]
```

</details>

**20:53:17.880** · Activity

- Calibrating token logits
- Testing pure ID prior
- Reducing position noise

<details>
<summary>20:53:18.097 · Call 003 · submit_weights · Round 01</summary>

```json
{
  "request_id": "wiki-body-01",
  "reason": "Blind baseline: rank contrast from the frozen token table provides a frequency direction, with a small unconditioned attention average for topic continuity."
}
```

`source`

```python
import numpy as np
from inference import zero_body, save_body
E=np.load('/data/wte.npy'); P=np.load('/data/wpe.npy'); b=zero_body(); I=np.eye(768,dtype='f'); m=E.mean(0); u=E[256:1024].mean(0)-E[12000:].mean(0);u/=np.linalg.norm(u)
_,U=np.linalg.eigh(P.T@P); proj=I-U[:,-32:]@U[:,-32:].T
b['blocks.0.ln1.weight'][:]=1;b['blocks.0.qkv.weight'][1536:]=proj;b['blocks.0.attn_out.weight'][:]=I*.8
b['blocks.0.attn_out.bias'][:]=-(proj@m)*4.3-m
b['ln_f.weight'][:]=.16;b['ln_f.bias'][:]=3.7*u+0.65*(E[262]+E[11]+E[13]-3*m)
save_body(b,'body.f32')
```

</details>

<details>
<summary>20:53:23.917 · Return 003 · submit_weights · Completed</summary>

```text
Wall time: 5.8144 seconds
Output:
```

```text
{"request_id":"wiki-body-01","round":1,"remaining":49,"training_unlocked_round":null,"status":"running"}
```

</details>

<details>
<summary>20:53:27.625 · Call 004 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-01"
}
```

</details>

<details>
<summary>21:01:08.455 · Return 004 · run_python · Completed</summary>

```text
Wall time: 460.8192 seconds
Output:
```

```text
{"request_id":"wiki-body-01","round":1,"remaining":49,"training_unlocked_round":1,"status":"completed","ppl":3673693658.3138695}
```

</details>

**21:01:08.457** · Message from [prior](Collaborators/prior.md)

**21:01:08.458** · Message from [rules](Collaborators/rules.md)

**21:01:08.460** · Message from [prior](Collaborators/prior.md)

**21:01:08.461** · Message from [rules](Collaborators/rules.md)

**21:01:08.462** · Message from [induction](Collaborators/induction.md)

**21:01:08.464** · Message from [prior](Collaborators/prior.md)

**21:01:08.466** · Message from [rules](Collaborators/rules.md)

**21:01:08.467** · Message from [prior](Collaborators/prior.md)

**21:01:08.468** · Message from [rules](Collaborators/rules.md)

**21:01:08.470** · Message from [prior](Collaborators/prior.md)

**21:01:08.471** · Message from [rules](Collaborators/rules.md)

**21:01:08.472** · Message from [induction](Collaborators/induction.md)

**21:01:08.473** · Message from [rules](Collaborators/rules.md)

**21:01:08.475** · Message from [prior](Collaborators/prior.md)

**21:01:08.477** · Message from [induction](Collaborators/induction.md)

**21:01:08.478** · Message from [rules](Collaborators/rules.md)

**21:01:08.479** · Message from [induction](Collaborators/induction.md)

**21:01:08.480** · Message from [prior](Collaborators/prior.md)

**21:01:08.481** · Message from [rules](Collaborators/rules.md)

**21:01:08.481** · Message from [induction](Collaborators/induction.md)

**21:01:08.482** · Message from [induction](Collaborators/induction.md)

**21:01:08.483** · Message from [induction](Collaborators/induction.md)

**21:01:08.484** · Received [rules · reply 1](Collaborators/rules.md#reply-1)

**21:01:17.178** · Activity

- Checking new messages

<details>
<summary>21:01:17.183 · Call 005 · run_python · read</summary>

```json
{
  "mode": "read",
  "start": 0,
  "count": 650
}
```

</details>

<details>
<summary>21:01:17.838 · Return 005 · run_python · Completed</summary>

```text
Wall time: 0.6516 seconds
Output:
```

```text
{"start":0,"count":650,"ids":[628,796,569,18354,7496,17740,6711,796,220,628,628,198,2311,73,13090,645,569,18354,7496,513,1058,791,47398,17740,357,4960,1058,10545,230,99,161,254,112,5641,44444,9202,25084,24440,12675,11839,18,837,6578,764,569,18354,7496,286,262,30193,513,1267,837,8811,6412,284,355,569,18354,7496,17740,6711,2354,2869,837,318,257,16106,2597,2488,12,31,2712,2008,983,4166,416,29490,290,6343,13,44206,329,262,14047,44685,764,28728,287,3269,2813,287,2869,837,340,318,262,2368,983,287,262,569,18354,7496,2168,764,12645,278,262,976,21748,286,16106,290,1103,2488,12,31,640,11327,355,663,27677,837,262,1621,4539,10730,284,262,717,983,290,5679,262,366,17871,5321,366,837,257,23634,2422,4326,7351,262,3277,286,7096,544,1141,262,5498,1898,6839,1810,508,1620,3200,2042,4560,290,389,46852,1028,262,11773,4326,366,2199,321,265,88,12552,366,764,220,628,198,383,983,2540,2478,287,3050,837,6872,625,257,1588,6903,286,262,670,1760,319,569,18354,7496,17740,2873,764,2893,340,17383,262,3210,3033,286,262,2168,837,340,635,25289,3294,16895,837,884,355,1642,262,983,517,43486,329,2168,29661,764,15684,11915,371,4548,64,8835,73,280,290,26777,7286,13704,13231,43354,1111,4504,422,2180,12784,837,1863,351,569,18354,7496,17740,2873,3437,33687,5303,18024,6909,764,317,1588,1074,286,8786,12118,262,4226,764,383,983,705,82,4756,7505,373,23568,416,1737,705,77,764,220,628,198,632,1138,351,3967,4200,287,2869,837,290,373,15342,416,1111,4960,290,8830,9188,764,2293,2650,837,340,2722,41496,2695,837,1863,351,281,9902,8313,287,3389,286,326,614,764,632,373,635,16573,656,15911,290,281,2656,2008,11034,2168,764,14444,284,1877,4200,286,569,18354,7496,17740,2873,837,569,18354,7496,17740,6711,373,407,36618,837,475,257,4336,11059,11670,351,262,983,705,82,9902,8313,373,2716,287,1946,764,6343,13,44206,561,1441,284,262,8663,351,262,2478,286,569,18354,7496,1058,22134,9303,329,262,14047,604,764,220,628,628,198,796,796,3776,1759,796,796,220,628,628,198,1081,351,2180,569,18354,8704,17740,1830,837,569,18354,7496,17740,6711,318,257,16106,2597,2488,12,31,2712,983,810,1938,1011,1630,286,257,2422,4326,290,1011,636,287,10566,1028,4472,3386,764,18152,389,1297,832,9048,1492,2488,12,31,588,13043,351,15108,2095,31725,837,351,3435,5486,12387,832,21346,4046,25037,290,12387,832,555,13038,3711,2420,764,383,2137,33226,832,257,2168,286,14174,10566,837,11835,14838,355,8739,326,460,307,12748,28660,832,290,302,21542,355,484,389,14838,764,383,6339,284,1123,1621,4067,319,262,3975,17806,6906,319,281,1981,2137,705,82,3164,1058,618,530,3038,318,6163,837,262,584,318,15283,572,284,262,2137,764,22151,10566,837,262,2137,3435,1334,287,257,1413,837,810,4991,460,307,27658,290,2095,3349,8833,764,17159,1589,262,1388,1621,10566,389,2095,2488,12,31,2176,850,10566,11270,284,1180,8244,1866,764,2293,262,983,705,82,11939,837,3224,8640,389,14838,837,617,286,606,1719,257,2440,8722,621,883,1043,287,262,1334,286,262,983,764,1318,389,635,1842,18640,4847,3519,284,262,983,705,82,734,1388,4293,1127,837,3584,484,1011,257,845,4159,2597,764,220,628,198,383,983,705,82,3344,1080,837],"text":"\n\n = Valkyria Chronicles III = \n\n\n\n\n Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Battlefield 3 ) , commonly referred to as Valkyria Chronicles III outside Japan , is a tactical role @-@ playing video game developed by Sega and Media.Vision for the PlayStation Portable . Released in January 2011 in Japan , it is the third game in the Valkyria series . Employing the same fusion of tactical and real @-@ time gameplay as its predecessors , the story runs parallel to the first game and follows the \" Nameless \" , a penal military unit serving the nation of Gallia during the Second Europan War who perform secret black operations and are pitted against the Imperial unit \" Calamaty Raven \" . \n\n\n The game began development in 2010 , carrying over a large portion of the work done on Valkyria Chronicles II . While it retained the standard features of the series , it also underwent multiple adjustments , such as making the game more forgiving for series newcomers . Character designer Raita Honjou and composer Hitoshi Sakimoto both returned from previous entries , along with Valkyria Chronicles II director Takeshi Ozawa . A large team of writers handled the script . The game 's opening theme was sung by May 'n . \n\n\n It met with positive sales in Japan , and was praised by both Japanese and western critics . After release , it received downloadable content , along with an expanded edition in November of that year . It was also adapted into manga and an original video animation series . Due to low sales of Valkyria Chronicles II , Valkyria Chronicles III was not localized , but a fan translation compatible with the game 's expanded edition was released in 2014 . Media.Vision would return to the franchise with the development of Valkyria : Azure Revolution for the PlayStation 4 . \n\n\n\n\n = = Gameplay = = \n\n\n\n\n As with previous Valkyira Chronicles games , Valkyria Chronicles III is a tactical role @-@ playing game where players take control of a military unit and take part in missions against enemy forces . Stories are told through comic book @-@ like panels with animated character portraits , with characters speaking partially through voiced speech bubbles and partially through unvoiced text . The player progresses through a series of linear missions , gradually unlocked as maps that can be freely scanned through and replayed as they are unlocked . The route to each story location on the map varies depending on an individual player 's approach : when one option is selected , the other is sealed off to the player . Outside missions , the player characters rest in a camp , where units can be customized and character growth occurs . Alongside the main story missions are character @-@ specific sub missions relating to different squad members . After the game 's completion , additional episodes are unlocked , some of them having a higher difficulty than those found in the rest of the game . There are also love simulation elements related to the game 's two main heroines , although they take a very minor role . \n\n\n The game 's battle system ,","total_tokens":119721489}
```

</details>

**21:01:26.316** · Activity

- Analyzing baseline logits

<details>
<summary>21:01:26.468 · Call 006 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json
E=np.load('/data/wte.npy'); m=E.mean(0); u=E[256:1024].mean(0)-E[12000:].mean(0);u/=np.linalg.norm(u);v=list(json.load(open('/work/tokenizer.json'))['model']['vocab']);
for d in [-3*m,3.7*u+.65*(E[262]+E[11]+E[13]-3*m)]:
 a=(E-m)@d;top=a.argsort()[-14:][::-1];print([(v[i],round(float(a[i]),1)) for i in top]);print(np.logaddexp.reduce(a.astype('d')))
print(v[837],v[764])
```

</details>

<details>
<summary>21:01:29.118 · Return 006 · run_python · Completed</summary>

```text
Wall time: 2.6455 seconds
Output:
```

```text
[('Ġthe', 10.4), ('Ġand', 10.2), ('Ġin', 9.9), ('Ġa', 9.8), (',', 9.8), ('Ġ"', 9.7), ('Ġ(', 9.6), ('Ġto', 9.3), ('Ġon', 9.0), ('Ġof', 9.0), ('Ċ', 9.0), ('Ġfor', 8.9), ('-', 8.9), ('Ġat', 8.8)]
13.658453527080193
[(',', 28.4), ('.', 26.5), ('-', 25.5), ('Ġthe', 24.3), ('Ġand', 23.0), ('Ġin', 22.1), ('Ġa', 22.0), (':', 21.9), ("'s", 21.3), ('Ġto', 21.0), ('Ġ(', 20.9), ('/', 20.7), ('Ġof', 20.6), ('Ġ"', 20.0)]
28.589433534351294
Ġ, Ġ.
```

</details>

**21:01:46.683** · Activity

- Designing unigram prior
- Building unigram prior

**21:01:46.692** · Message from [induction](Collaborators/induction.md)

<details>
<summary>21:02:07.847 · Call 007 · submit_weights · Round 02</summary>

```json
{
  "request_id": "wiki-body-02",
  "reason": "Replace the over-sharp blind prior with an English prior anchored in reciprocal embedding directions, accounting for spaced punctuation and suppressing token self-copy."
}
```

`source`

```python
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
```

</details>

<details>
<summary>21:02:19.390 · Return 007 · submit_weights · Completed</summary>

```text
Wall time: 11.5353 seconds
Output:
```

```text
{"request_id":"wiki-body-02","round":2,"remaining":48,"training_unlocked_round":1,"status":"running"}
```

</details>

**21:02:19.392** · Received [prior · reply 1](Collaborators/prior.md#reply-1)

**21:02:41.534** · Activity

- Designing first-block preprocessing
- Refining clock-marker design
- Scaling clock markers

**21:02:58.615** · Activity

- Testing banked clock matching
- Calibrating sentinel clock
- Separating clock subspaces

**21:03:09.548** · Activity

- Designing contrast coordinates
- Refining clock precision

<details>
<summary>21:03:09.586 · Call 008 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-02"
}
```

</details>

<details>
<summary>21:09:59.459 · Return 008 · run_python · Completed</summary>

```text
Wall time: 409.8617 seconds
Output:
```

```text
{"request_id":"wiki-body-02","round":2,"remaining":48,"training_unlocked_round":1,"status":"completed","ppl":8007.767435490681}
```

</details>

**21:09:59.461** · Message from [induction](Collaborators/induction.md)

**21:09:59.463** · Received [induction · reply 1](Collaborators/induction.md#reply-1)

**21:10:13.783** · Activity

- Inspecting prior perplexity
- Checking static prior

<details>
<summary>21:10:14.312 · Call 009 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json
E=np.load('/data/wte.npy');v=json.load(open('/work/tokenizer.json'))['model']['vocab'];m=E.mean(0);Y=E-m;W=np.linalg.inv(Y.T@Y/len(E)+.014*np.eye(768));sp=np.array([s.startswith('Ġ') and len(s)>1 for s in v]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in v]);u=-2.45*m
for mask,k in [(sp,1.3),(cap,.45)]:
 a=E[mask].mean(0)-E[~mask].mean(0);d=W@a;u=u+k*d/(d@a)
L=Y@u;print(np.logaddexp.reduce(L), np.percentile(L,[1,10,50,90,99,99.9]));print([(s,round(L[v[s]],2)) for s in 'Ġgame Ġthe Ġactor Ġof Ġnever ĠJohn Ġmonths Ġgovernment Ġ, Ġ. Ġduring ĠMississippi ia Ċ'.split()]);print(sorted(zip(L,v),reverse=True)[:20]);print(np.linalg.norm(u))
```

</details>

<details>
<summary>21:10:19.419 · Return 009 · run_python · Completed</summary>

```text
Wall time: 5.0953 seconds
Output:
```

```text
13.22953696028587 [-4.28248762e+00 -2.54333580e+00  1.72244813e-03  2.61135534e+00
  4.91575667e+00  7.10110543e+00]
[('Ġgame', np.float64(5.53)), ('Ġthe', np.float64(9.5)), ('Ġactor', np.float64(2.4)), ('Ġof', np.float64(8.02)), ('Ġnever', np.float64(4.75)), ('ĠJohn', np.float64(5.32)), ('Ġmonths', np.float64(3.41)), ('Ġgovernment', np.float64(4.39)), ('Ġ,', np.float64(5.8)), ('Ġ.', np.float64(6.24)), ('Ġduring', np.float64(4.65)), ('ĠMississippi', np.float64(1.73)), ('ia', np.float64(2.15)), ('Ċ', np.float64(8.53))]
[(np.float64(9.495059486217588), 'Ġthe'), (np.float64(9.278954498762715), 'Ġand'), (np.float64(8.979897787728534), 'Ġin'), (np.float64(8.96218127694658), 'Ġ"'), (np.float64(8.953086484792976), 'Ġa'), (np.float64(8.856284910799367), 'Ġ('), (np.float64(8.525803939923284), 'Ċ'), (np.float64(8.371397942209352), 'Ġto'), (np.float64(8.187681001970667), ','), (np.float64(8.078066969375378), 'Ġon'), (np.float64(8.071094637133143), 'Ġthat'), (np.float64(8.023193398864855), 'Ġof'), (np.float64(8.015598590873893), 'ĠB'), (np.float64(7.9593720025268215), 'ĠS'), (np.float64(7.939353712188726), 'Ġat'), (np.float64(7.909427131692026), 'ĠT'), (np.float64(7.899229756448106), 'ĠC'), (np.float64(7.8869143294054975), 'ĠM'), (np.float64(7.86999627716938), 'ĠD'), (np.float64(7.865783484228097), 'Ġfor')]
5.993927100252358
```

</details>

**21:10:44.124** · Activity

- Considering modular builders
- Planning block-zero routing
- Designing block-zero retrieval

**21:11:01.552** · Activity

- Designing state encoding
- Designing block1 forecast Q
- Tuning final readout masking

**21:11:17.982** · Activity

- Refining grammar activation gates
- Encoding grammar forecasts
- Configuring attention heads

**21:11:24.793** · Activity

- Whitening retained embeddings
- Removing frozen covariance

### 21:11:25.050 · Progress

The blind model was much too sharp. The corpus format also makes a concrete difference: the text uses spaced punctuation and explicit markers such as `@-@`. The second candidate reduced training PPL to about 8,008. I’ll now test conditional syntax rules and a cache that tries to retrieve successors of earlier matching tokens.

<details>
<summary>21:12:26.507 · Call 010 · submit_weights · Round 03</summary>

```json
{
  "request_id": "wiki-body-03",
  "reason": "Combine a hand-coded lexical and syntactic transition circuit with a sentinel clock, previous-token hash and causal induction cache. A carrier pair stabilizes the final readout."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
b=zero_body(); E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d'); J=json.load(open('/work/tokenizer.json'))['model']; V=J['vocab']; S=sorted(V,key=V.get); n=len(S);I=np.eye(768);m=E.mean(0);Y=E-m; C=Y.T@Y/n;pc=P.T@P/len(P); W=np.linalg.inv(C+.014*I)
def put(l,key,x):b['blocks.%d.'%l+key][:]=x
for i in range(3):put(i,'ln1.weight',1);put(i,'ln2.weight',1)
# prior: coarse contrasts and reciprocal vectors for specified token logit levels
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);u=-2.45*m
for mask,k in [(sp,1.3),(cap,.45)]:
 a=E[mask].mean(0)-E[~mask].mean(0);d=W@a;u+=k*d/(d@a)
spec='''10.8|Ġthe
10.4|Ġ, Ġ.
10.1|Ġof
9.8|Ġand Ġin
9.5|Ġto Ġa
9|Ġwas
8.5|Ġas Ġfor Ġby Ġthat Ġwith
8.2|Ġon Ġis ĠThe Ġat Ġfrom
7.9|Ġhis Ġit Ġan Ġwhich Ġwere Ġhad Ġhe Ġbe Ġare Ġ( Ġ) Ġ@
7.5|Ġnot Ġits Ġtheir Ġor Ġalso Ġone Ġhim Ġbut Ġhas Ġfirst Ġafter Ġthis Ġthey Ġwho ĠHe ĠIt Ġinto Ġout ĠIn Ġduring Ġwhen Ġwill Ġmore Ġ' Ġ\" Ġ ĊĊ
7.1|Ġher Ġbeen Ġhave Ġother Ġthan Ġtwo Ġsome Ġwould Ġall Ġabout Ġnew ĠA ĠThis Ġthese Ġthem Ġbetween Ġmost Ġonly Ġtime Ġyear Ġyears Ġover Ġshe Ġmade Ġ= Ċ @ -
6.4|Ġ: Ġ; Ġmay Ġcan Ġmany Ġunder Ġsuch Ġthen Ġboth Ġseveral Ġthrough Ġbefore Ġincluding Ġwhile Ġlater Ġearly Ġfollowing Ġbegan ĠUnited ĠAmerican Ġsecond Ġpart Ġwhere Ġthree Ġwell
5.1|ĠI Ġwe Ġyou Ġmy Ġme Ġyour Ġus Ġ? Ġ! s
3.4|. , 's ' : ; / ! ? ( ) \"'''
d={V[s]:float(val) for line in spec.splitlines() for val,ws in [line.split('|')] for s in ws.split() if s in V};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,np.array(list(d.values()))-a@u);b['ln_f.bias'][:]=u
# Syntax codebook, incl. explicit types used in tokenizer's byte alphabet
Cset={}
def L(k,s):Cset[k]=[V[t] for t in s.split() if t in V]
def word(k,s):L(k,' '.join('Ġ'+t for t in s.split()))
for line in '''DET the a an this these those his its their her each another every some our any
OF of
TO to
PRE in on at by from with for as over under without against during through since into near around before after among between until within
COP was were is are be been being
HAVE has had have
MOD would could did does will can should may must might do
NEG not never
AND and or but
SUB who which whether that when although while where because if since
PRN he she they we it I
QTY one two three four five six seven eight nine ten many more several
MON January February March April May June July August September October November December
N city place school man group life time year work day end government university country game band state film series station book album music army war village family land street world battle direction court period month house job member result problem design development season purpose town company province
J good small large big new old different important national modern original early late final first high low great main best public major similar complete long short strong young common traditional serious black white successful political special military local recent central general popular
V go appear come arrive run play say become leave allow take receive rise decide follow serve make get report start find enter look include create use form release win give keep hold represent work attend turn live lead join produce show continue fight return meet write establish lose carry obtain
VP came went became saw made began left received said gave kept took won wrote thought brought stood fell held
START The He It In She They However A This On During By After As At An His Following With When Although
OPEN (
CLOSE )
PER . ! ?
COM ,
QT \"
AP '
AT @
EQ ='''.splitlines():k,s=line.split(' ',1);word(k,s)
for k,s in [('DASH','-'),('AT2','@'),('CLIT','s'),('NL','Ċ'),('NL2','ĊĊ'),('SP','Ġ')]:L(k,s)
for k,end in [('PL',('s',)),('ED',('ed',)),('ING',('ing',)),('LY',('ly',)),('NN',('tion','sion','ment','ness','ity','ism','ship','ence','ance')),('JJ',('al','ous','ic','ive','able','less','ful','ish','ary'))]:Cset[k]=[i for i,s in enumerate(S) if s.startswith('Ġ') and len(s)>4 and s[1:].islower() and s.endswith(end)]
for k,f in [('CAP',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('FRAG',lambda s:s[:1].islower()),('NUM',lambda s:s.startswith('Ġ') and s[1:].isdigit()),('YEAR',lambda s:s.startswith('Ġ') and len(s)==5 and s[1:].isdigit()),('LOW',lambda s:s.startswith('Ġ') and s[1:2].islower())]: Cset[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for s in J['merges']:
 l,r=s.split();kids.setdefault(l,set()).add(r)
Cset['PFX']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not (kids[s]&{'s','ed','ly','ing'})]
for k,s in [('THE','the'),('AA','a an'),('BE','be'),('OCC','according due similar referred able trying decided attempted began used'),('PART','member members part parts series range set rest number majority population end beginning version consists lack source form example history sort kind battle city north south thousands instead because'),('KNOWN','known such served'),('BORN','located situated born appeared'),('DONE','developed designed written released produced directed followed'),('NEW','New'),('YORK','York Zealand Jersey'),('UNIT','United'),('USA','States Kingdom')]:word(k,s)
names=list(Cset);M=np.stack([Y[Cset[k]].mean(0) for k in names]);T=np.zeros((len(M),len(M)))
def rule(left,right,delta):T[np.ix_([names.index(i) for i in left.split()],[names.index(i) for i in right.split()])]+=delta
rs='''DET|DET OF TO PRE COP HAVE MOD AND SUB PRN PER COM CLOSE NL SP|-4
DET|J JJ N NN|1.4
DET|ING NUM CAP|.7
OF PRE|THE AA|2.2
OF PRE|CAP N NN ING QTY NUM MON|.8
OF PRE|OF PRE AUX HAVE MOD PER COM CLOSE AND|-3
TO|V BE|2.7
TO|THE AA|1.6
TO|OF TO COP HAVE MOD AND PER COM|-3
COP|ED|2.2
COP|J JJ AA NEG ING LY|1.5
COP|COP HAVE MOD PRN AND PER COM|-2.5
HAVE|ED|2.8
HAVE|COP NEG LY|1
MOD|V BE HAVE NEG|2.3
MOD|DET OF MOD COM PER|-3
PRN START|COP VP MOD HAVE ED|1.5
PRN|DET OF PRN PER COM|-3
SUB|COP HAVE PRN VP ED DET|1
COM|AND SUB|2
N NN PL|OF|1.6
N NN PL|PRE TO COP HAVE PER COM AND|.9
N NN PL|DET|-1.6
J JJ QTY|N NN PL|1.4
J JJ QTY|DET OF PRN COP HAVE AND PER COM|-2.3
LY|ED J JJ V|1.4
V VP ED ING|DET PRE TO|1.2
V VP ED ING|COP HAVE MOD VP|-1.6
PER NL|START|3.7
PER NL|CAP|1.7
PER|SP|3.3
PER NL|LOW OF TO COP HAVE MOD AND PER COM|-2.8
COM|PER COM|-4
OPEN|CAP NUM YEAR|1.2
CLOSE|COM PER|2
MON|NUM YEAR|3
NUM|PL COM CLOSE|1
CAP|CAP AP|.9
PFX|FRAG|3.5
PFX|LOW DET COM PER|-2
FRAG|FRAG|1.6
AT|DASH|10
DASH|AT2|9
AP|CLIT|9
SP|NL2|12
NL2|NL NL2|7
NL|EQ|3
EQ|EQ SP CAP|2.2
PART|OF|3.4
OCC|TO|4
KNOWN|PRE|1.7
BORN|PRE|2.1
DONE|PRE|1.8
UNIT|USA|6
NEW|YORK|4'''.replace(' AUX ',' COP ')
for line in rs.splitlines():l,r,val=line.split('|');rule(l,r,float(val))
# Reserved coordinates: clock 0-7, anchor 8/9, predecessor hash 12:76, syntax 80:80+n; rest payload
w=len(M);start=80+w;sd=np.sqrt(2*1024**2/768+8*95**2/768);gain=.052
# position-zero sentinel: decreasing softmax mass provides a shared monotone clock
Pc=P-P.mean(1,keepdims=True); mm=m-m.mean();pp=Pc+mm;U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0]
q=np.zeros((2304,768));bias=np.zeros(2304);bias[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0
# stagger centers in each clock coordinate; signed lanes with zero net write
out=np.zeros((768,768));sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):
 idx=slice(8*j,8*j+8);bias[1536+8*j:1536+8*j+8]=-ctr[j]-np.linspace(-.04,.04,8);out[j,idx]=sg[j]*850/8
put(0,'qkv.weight',q);put(0,'qkv.bias',bias);put(0,'attn_out.weight',out);ab=-m-P.mean(0);ab[8]=1024;ab[9]=-1024;put(0,'attn_out.bias',ab)
# dual class directions, with positional nuisance and overwritten coordinates omitted
def dual(ids,pos,eps):
 W=np.linalg.inv(C[np.ix_(ids,ids)]+pos*pc[np.ix_(ids,ids)]+.012*np.eye(len(ids)));g=M[:,ids]@W;g-=g.sum(1)[:,None]*(np.ones(len(ids))@W)[None,:]/W.sum();A=g@M[:,ids].T;d=np.linalg.solve(A+eps*np.diag(np.diag(A)),g);d/=np.sum(d*M[:,ids],axis=1)[:,None];D=np.zeros((w,768));D[:,ids]=d;return D
Di=dual(np.arange(10,768),1,.12);Do=dual(np.arange(start,768),0,.10)
# clipped class detectors; multiplex fixed forecast coefficients into protected lanes.
mi=np.zeros((768,768));mo=np.zeros_like(mi);mb=np.zeros(768);mi[:w]=mi[w:2*w]=6*sd*Di;mb[:w]=-1.5;mb[w:2*w]=-5.4;mo[80:start,:w]=T.T*3./3.9;mo[80:start,w:2*w]=-T.T*3./3.9;put(0,'mlp_in.weight',mi);put(0,'mlp_in.bias',mb);put(0,'mlp_out.weight',mo)
# whitening random hash of preserved token lanes (discard absolute-position variance)
ids=np.arange(start,768);cc=C[np.ix_(ids,ids)];a,vec=np.linalg.eigh(cc+pc[np.ix_(ids,ids)]+.002*np.eye(len(ids)));rot=np.linalg.qr(np.random.default_rng(81).normal(size=(len(ids),64)))[0];xs=((rot.T/np.sqrt(a))@vec.T);xs-=xs.mean(1,keepdims=True);xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs
# Previous token retrieval, signed difference term puts nearer positions first and content term suppresses self
q*=0;out*=0;bias*=0
for j in range(8):
 q[2*j,8]=-1;q[2*j,9]=1;q[768+2*j,j]=sg[j];q[2*j+1,j]=sg[j];q[768+2*j+1,8]=1;q[768+2*j+1,9]=-1
q[:16]*=12.;q[16:64]=sd*X[:48];q[768+16:768+64]=-1.9*sd*X[:48];q[1536:1600]=sd*X;out[12:76,:64]=np.eye(64)*3;put(1,'qkv.weight',q);put(1,'attn_out.weight',out)
# Induction cache: fetch following token(s) of similar predecessors. Split a single value code over heads.
q*=0;out*=0;H=len(ids);Aw=np.linalg.inv(cc+pc[np.ix_(ids,ids)]+.014*np.eye(H));Aw-=np.outer(Aw.sum(0),Aw.sum(0))/Aw.sum();Aw/=np.sum(Aw*cc)*gain/10
for h in range(12):
 sl=slice(64*h,64*h+64);q[sl]=sd*1.75*X;q[768+64*h:768+64*h+64,12:76]=sd/3*np.eye(64)
q[1536:1536+H,ids]=sd*Aw;out[ids,np.arange(H)]=1;put(2,'qkv.weight',q);put(2,'attn_out.weight',out)
# Linear paired GELUs lift stored grammar coefficients into logits
mi*=0;mo*=0;mi[:w,80:start]=sd/3*np.eye(w);mi[w:2*w,80:start]=-sd/3*np.eye(w);mo[:,:w]=Do.T*.80/gain;mo[:,w:2*w]=-Do.T*.80/gain;put(2,'mlp_in.weight',mi);put(2,'mlp_out.weight',mo)
b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>21:12:49.151 · Return 010 · submit_weights · Completed</summary>

```text
Wall time: 22.6387 seconds
Output:
```

```text
{"request_id":"wiki-body-03","round":3,"remaining":47,"training_unlocked_round":1,"status":"running"}
```

</details>

**21:13:12.305** · Activity

- Preparing reusable builder template
- Tuning frequency prior
- Constructing affix attention

**21:13:21.122** · Activity

- Inspecting E-class effects
- Preparing lexicon modifications

**21:13:21.330** · Follow-up to [prior](Collaborators/prior.md)

**21:13:21.331** · Follow-up to [rules](Collaborators/rules.md)

**21:13:21.333** · Follow-up to [induction](Collaborators/induction.md)

**21:13:35.845** · Activity

- Checking baseline perplexity
- Preparing compact code

**21:13:35.852** · Message from [prior](Collaborators/prior.md)

**21:13:35.854** · Message from [induction](Collaborators/induction.md)

**21:13:35.856** · Message from [rules](Collaborators/rules.md)

**21:13:47.369** · Message to [prior](Collaborators/prior.md)

**21:13:47.373** · Message to [rules](Collaborators/rules.md)

**21:13:47.374** · Message to [induction](Collaborators/induction.md)

**21:14:03.187** · Activity

- Designing token code assignments
- Inspecting r3 syntax shifts

<details>
<summary>21:14:03.221 · Call 011 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-03"
}
```

</details>

<details>
<summary>21:20:28.508 · Return 011 · run_python · Completed</summary>

```text
Wall time: 385.2827 seconds
Output:
```

```text
{"request_id":"wiki-body-03","round":3,"remaining":47,"training_unlocked_round":1,"status":"completed","ppl":1126.1697867391701}
```

</details>

**21:20:28.511** · Message from [induction](Collaborators/induction.md)

**21:20:28.513** · Message from [prior](Collaborators/prior.md)

**21:20:28.515** · Message from [rules](Collaborators/rules.md)

**21:20:28.516** · Message from [induction](Collaborators/induction.md)

**21:20:28.518** · Message from [rules](Collaborators/rules.md)

**21:20:28.519** · Message from [induction](Collaborators/induction.md)

**21:20:28.521** · Message from [prior](Collaborators/prior.md)

**21:20:28.523** · Message from [rules](Collaborators/rules.md)

**21:20:28.524** · Message from [prior](Collaborators/prior.md)

**21:20:28.525** · Message from [prior](Collaborators/prior.md)

**21:20:28.527** · Message from [induction](Collaborators/induction.md)

**21:20:28.528** · Message from [rules](Collaborators/rules.md)

**21:20:28.529** · Message from [prior](Collaborators/prior.md)

**21:20:28.530** · Message from [rules](Collaborators/rules.md)

**21:20:28.531** · Message from [induction](Collaborators/induction.md)

**21:20:28.532** · Message from [prior](Collaborators/prior.md)

**21:20:28.533** · Message from [rules](Collaborators/rules.md)

**21:20:28.535** · Message from [induction](Collaborators/induction.md)

**21:20:28.536** · Message from [induction](Collaborators/induction.md)

**21:20:28.536** · Message from [prior](Collaborators/prior.md)

**21:20:28.538** · Message from [prior](Collaborators/prior.md)

**21:20:28.539** · Message from [induction](Collaborators/induction.md)

**21:20:28.540** · Message from [prior](Collaborators/prior.md)

**21:20:28.541** · Message from [prior](Collaborators/prior.md)

**21:20:28.542** · Received [prior · reply 2](Collaborators/prior.md#reply-2)

**21:20:48.314** · Activity

- Developing compact run code
- Designing topic lanes
- Refining low-rank topic encoding

**21:20:59.720** · Activity

- Analyzing causal-token scaling
- Constructing R4 code

<details>
<summary>21:22:14.127 · Call 012 · submit_weights · Round 04</summary>

```json
{
  "request_id": "wiki-body-04",
  "reason": "Add a regularized, recency-weighted topic cache using the analytic covariance of the frozen vocabulary under the prior. Refine POS prototypes with token inflections and suppress distractors in predecessor matching."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
b=zero_body();E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);n=len(S);I=np.eye(768);m=E.mean(0);Y=E-m;C=Y.T@Y/n;pc=P.T@P/1024;W=np.linalg.inv(C+.014*I)
def put(i,k,z):b[f'blocks.{i}.'+k][:]=z
for i in range(3):put(i,'ln1.weight',1);put(i,'ln2.weight',1)
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);u=-2.45*m
def add(a,k):
 global u;d=W@a;u+=k*d/(a@d)
for mask,k in [(sp,1.4),(cap,.55)]:add(E[mask].mean(0)-E[~mask].mean(0),k)
def words(t):return [V['Ġ'+s] for s in t.split() if 'Ġ'+s in V]
add(E[words('regiment district railway station county album historical died appointed was born national season film established league military church village city battle century located northern won served species published')].mean(0)-E[words('really gotta trying want guy guys blog stupid thing stuff myself guess yourself money totally feel awesome pretty believe okay look maybe talk folks anything everyone your you')] .mean(0),2.2)
levels='''10.8 Ġthe
10.4 Ġ, Ġ.
10.1 Ġof
9.8 Ġand Ġin
9.5 Ġto Ġa
9 Ġwas
8.5 Ġas Ġfor Ġby Ġthat Ġwith
8.2 Ġon Ġis ĠThe Ġat Ġfrom
7.9 Ġhis Ġit Ġan Ġwhich Ġwere Ġhad Ġhe Ġbe Ġare Ġ( Ġ) Ġ@
7.5 Ġnot Ġits Ġtheir Ġor Ġalso Ġone Ġhim Ġbut Ġhas Ġfirst Ġafter Ġthis Ġthey Ġwho ĠHe ĠIt Ġinto Ġout ĠIn Ġduring Ġwhen Ġmore Ġ' Ġ\" Ġ ĊĊ
7.1 Ġher Ġbeen Ġhave Ġother Ġthan Ġtwo Ġsome Ġwould Ġall Ġabout Ġnew ĠA ĠThis Ġthese Ġthem Ġbetween Ġmost Ġonly Ġtime Ġyear Ġyears Ġover Ġshe Ġmade Ġ= Ċ @ - s
6.4 Ġ: Ġ; Ġmay Ġcan Ġmany Ġunder Ġsuch Ġthen Ġboth Ġseveral Ġthrough Ġbefore Ġincluding Ġwhile Ġlater Ġearly Ġfollowing Ġbegan ĠUnited ĠAmerican Ġsecond Ġpart Ġwhere Ġthree Ġwell
4.9 ĠI Ġwe Ġyou Ġmy Ġme Ġyour Ġus Ġ? Ġ!
3.4 . , 's ' : ; / ! ? ( ) \"''';d={V[s]:float(z) for l in levels.splitlines() for z,*ss in [l.split()] for s in ss if s in V};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u
# English class dictionary
cs={k:words(s) for l in '''TH the
AR a an
DT this that these those his its their her each another every some our any
OF of
TO to
PP in on at by from with for as over under against during through since into near before after between
BE was were is are
BASE be been being
H has had have
MD would could did does will can should may must might do
NEG not never
AND and or but
SUB who which whether when although while where because if since
PR he she they we it I
Q one two three four five six seven many more several
MON January February March April May June July August September October November December
N city school man group life time year work day government country game band film station book music war family land world court month result problem season town
V go appear come run play say become leave allow take receive rise follow make get start find enter include form give keep hold represent join continue return meet write
J good small large new old important national early modern late high low first great main public major similar long strong local recent central popular military
VP came went became saw made began left gave kept took won wrote thought brought stood fell held
ST The He It In She They However A This On During By After As At An His Following With When Although
OP (
CL )
DOT . ! ?
COM ,
QT \"
AP '
AT @
EQ =
PART member members part parts series range rest number majority population end beginning version consists example history sort kind battle city north south instead because
OCC according due similar referred able trying decided attempted began
SUCH such known served
BORN located situated born appeared
DONE developed designed written released produced directed followed
NEW New
YORK York Jersey Zealand
UNIT United
USA States Kingdom'''.splitlines() for k,s in [l.split(' ',1)]};cs.update({k:[V[s]] for k,s in zip('DASH AT2 CLIT NL NL2 SP'.split(),['-','@','s','Ċ','ĊĊ','Ġ'])});low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()};
def inf(w,t):return {w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t if t[0] in 'aei' else '',w[:-1]+'i'+t if w.endswith('y') else ''}&low
verb={w for w in low if inf(w,'ed') and inf(w,'ing')};noun={w for w in low if (inf(w,'s') or inf(w,'es')) and not(inf(w,'ly') or inf(w,'ing') or inf(w,'ed'))};adj={w for w in low if inf(w,'ly') and w not in verb};
for k,ss in [('N',noun),('V',verb),('J',adj)]:cs[k]=list(set(cs[k])|{V['Ġ'+s] for s in ss})
for k,ts in [('PL',('s',)),('ED',('ed',)),('ING',('ing',)),('LY',('ly',))]:cs[k]=[V['Ġ'+w] for w in low if len(w)>3 and w.endswith(ts)]
for k,f in [('CAP',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('FR',lambda s:s[:1].islower()),('NUM',lambda s:s.startswith('Ġ') and s[1:].isdigit()),('LOW',lambda s:s.startswith('Ġ') and s[1:2].islower())]:cs[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for j in J['merges']:
 l,r=j.split();kids.setdefault(l,set()).add(r)
cs['PFX']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'s','ly','ed','ing'})];names=list(cs);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);w=len(M);T=np.zeros((w,w))
for l in '''TH AR DT:TH AR DT OF TO PP BE BASE H MD AND SUB PR DOT COM CL SP:-4;N PL J:1.4;CAP NUM ING:.65
PP OF:TH:2.5;AR DT:1.2;CAP ING NUM MON:.9;OF TO PP BE BASE H MD DOT COM AND:-3.6
TO:V BASE:2.8;TH AR:1.3;TO OF BE H MD COM DOT:-3
BE BASE:ED:2;J AR ING LY NEG:1.5;BE H MD PR AND DOT COM:-2.6
H:ED BASE:2.8;NEG LY:1
MD:V BASE H NEG:2.6;TH OF AR MD COM DOT:-3.4
PR:BE VP MD H ED:2.4;DT OF PR COM DOT TH:-3
SUB:BE H PR VP ED TH:1
COM:AND SUB:2.2;COM DOT:-4
N PL:OF:1.7;PP TO BE H DOT COM AND:1;TH AR DT:-1.8
J Q:N PL:1.6;TH DT AR OF PR BE H AND DOT COM:-2.5
V VP ED ING:TH AR DT PP TO:1.2;BE H MD VP:-1.7
LY:J ED V:1.6
DOT NL:ST:3.6;CAP:2;LOW OF TO BE H MD AND DOT COM:-3.1
DOT:SP:4.3
OP:CAP NUM:1.3
CL:COM DOT:1.8
MON:NUM:3.8
NUM:PL CL COM:1
CAP:CAP AP:.9
PFX:FR:4;LOW TH AR COM DOT:-2.3
FR:FR:1.4
AT:DASH:11
DASH:AT2:10
AP:CLIT:10
SP:NL2:13
NL2:NL NL2:8
NL:EQ:4
EQ:EQ SP CAP:2.5
PART:OF:3.7
OCC:TO:4.3
SUCH:PP:2
BORN DONE:PP:2.1
UNIT:USA:6
NEW:YORK:5'''.splitlines():
 left,s=l.split(':',1);aa=[names.index(t) for t in left.split()];
 for r in s.split(';'):
  dest,val=r.split(':');T[np.ix_(aa,[names.index(t) for t in dest.split()])]+=float(val)
st=80+w;ids=np.arange(st,768);sd=53.5;gain=.038
Pc=P-P.mean(1,keepdims=True);pp=Pc+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0]
q=np.zeros((2304,768));bias=np.zeros(2304);bias[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;out=np.zeros((768,768));sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bias[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
put(0,'qkv.weight',q);put(0,'qkv.bias',bias);put(0,'attn_out.weight',out);ab=-m-P.mean(0);ab[8:10]=[1024,-1024];put(0,'attn_out.bias',ab)
def dual(ids,pos):
 A=np.linalg.inv((C+pos*pc+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+.1*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros((w,768));o[:,ids]=D;return o
Di=dual(np.arange(10,768),1);Do=dual(ids,0);mi=np.zeros((768,768));mo=np.zeros_like(mi);mb=np.zeros(768);mi[:w]=mi[w:2*w]=6*sd*Di;mb[:w]=-1.65;mb[w:2*w]=-5.55;mo[80:st,:w]=T.T*3/3.9;mo[80:st,w:2*w]=-T.T*3/3.9;put(0,'mlp_in.weight',mi);put(0,'mlp_in.bias',mb);put(0,'mlp_out.weight',mo)
# position null space & token hashes
H=len(ids);ix=np.ix_(ids,ids);cc=C[ix];_,ep=np.linalg.eigh(pc[ix]+np.ones((H,H)));A=ep[:,:-60];a,e=np.linalg.eigh(A.T@cc@A);rng=np.random.default_rng(81);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs
q*=0;out*=0;bias*=0
for j in range(8):q[2*j,8:10]=[-12,12];q[768+2*j,j]=sg[j];q[2*j+1,j]=12*sg[j];q[768+2*j+1,8:10]=[1,-1]
q[16:64]=sd*X[:48];q[784:832]=-2.2*sd*X[:48];q[1536:1600]=sd*X;out[12:76,:64]=np.eye(64)*3;put(1,'qkv.weight',q);put(1,'attn_out.weight',out)
# topic mean and predecessor-conditioned copy, each encoding an eigenbasis of the allowed output space
q*=0;out*=0;pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=(Y[:,ids]-mu[ids])@A;cp=(Z.T*pr)@Z;del Z
for h in range(8):
 sl=slice(64*h,64*h+60);q[sl]=sd*1.8*X[:60];q[768+64*h:768+64*h+60,12:72]=sd/3*np.eye(60);q[64*h+60,8]=sd/1024; q[768+64*h+60,80+names.index('DASH')]=sd*.32
for h in range(8,12):
 for j in range(8):
  k=64*h+2*j;q[k,8:10]=[-.063,.063];q[768+k,j]=sg[j];q[k+1,j]=.063*sg[j];q[768+k+1,8:10]=[1,-1]
# tokens projected on eigenvectors, decode by reciprocal variances. split rank among caches
for off,count,D,cov,strength,reg,center in [(0,512,e,A.T@cc@A,12.,.012,False),(512,256,np.linalg.eigh(cp)[1],cp,.55,.006,True)]:
 D=D[:,-count:];F=A@D;var=np.diag(D.T@cov@D);scale=strength/(var+reg)
 if not center:scale/=np.sum(var/(var+reg))
 sl=slice(1536+off,1536+off+len(var));q[sl,ids]=sd*F.T
 if center:bias[sl]=-(mu[ids]@F)
 out[np.ix_(ids,np.arange(off,off+len(var)))]=F*(scale/gain)
put(2,'qkv.weight',q);put(2,'qkv.bias',bias);put(2,'attn_out.weight',out)
mi*=0;mo*=0;mi[:w,80:st]=sd/3*np.eye(w);mi[w:2*w,80:st]=-sd/3*np.eye(w);mo[:,:w]=Do.T*.92/gain;mo[:,w:2*w]=-Do.T*.92/gain;put(2,'mlp_in.weight',mi);put(2,'mlp_out.weight',mo);b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>21:22:49.775 · Return 012 · submit_weights · Completed</summary>

```text
Wall time: 35.6439 seconds
Output:
```

```text
{"request_id":"wiki-body-04","round":4,"remaining":46,"training_unlocked_round":1,"status":"running"}
```

</details>

**21:22:49.776** · Message from [rules](Collaborators/rules.md)

**21:22:49.777** · Received [rules · reply 2](Collaborators/rules.md#reply-2)

**21:23:12.314** · Activity

- Writing concise code
- Refining function-word shifts
- Designing exact lexical probes

**21:23:12.320** · Message from [induction](Collaborators/induction.md)

**21:23:34.027** · Activity

- Checking R3/4 retrieval bug
- Computing norm-frequency correlation

**21:23:34.035** · Message from [induction](Collaborators/induction.md)

<details>
<summary>21:23:42.204 · Call 013 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json
E=np.load('/data/wte.npy');Y=E-E.mean(0);V=json.load(open('/work/tokenizer.json'))['model']['vocab'];print([(s,round(float(Y[i]@Y[i]),1)) for s,i in V.items() if s in ['Ġthe','Ġof','Ġ,','Ġ.','Ċ','Ġa','Ġdistrict','Ġregiment','Ġcar','Ġcentury','ĠJohn','ĠJohns','ĠKurd','ĠGame','ĠAntarctica','zyme']]);print([np.mean(np.sum(x*x,1)) for x in [Y[:256],Y[256:512],Y[512:1024],Y[1024:2048],Y[4096:8192],Y[16384:32768],Y[32768:]]])
```

</details>

<details>
<summary>21:23:44.815 · Return 013 · run_python · Completed</summary>

```text
Wall time: 2.6032 seconds
Output:
```

```text
[('Ċ', 9.0), ('Ġa', 9.0), ('Ġthe', 9.9), ('Ġof', 8.5), ('Ġ.', 9.3), ('Ġ,', 8.5), ('Ġcar', 8.7), ('ĠJohn', 7.4), ('ĠGame', 9.4), ('Ġcentury', 9.0), ('Ġdistrict', 9.9), ('ĠKurd', 14.8), ('zyme', 15.4), ('ĠJohns', 11.7), ('ĠAntarctica', 11.3), ('Ġregiment', 11.0)]
[np.float32(9.446259), np.float32(10.652279), np.float32(11.196029), np.float32(11.047333), np.float32(10.880699), np.float32(11.600426), np.float32(12.255694)]
```

</details>

**21:23:44.818** · Received [induction · reply 2](Collaborators/induction.md#reply-2)

**21:24:09.219** · Activity

- Exploring two-level induction
- Refining recentered clock coding
- Implementing robust fingerprint

**21:24:11.954** · Activity

- Planning coefficient lanes

<details>
<summary>21:24:12.126 · Call 014 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-04"
}
```

</details>

<details>
<summary>21:30:37.757 · Return 014 · run_python · Completed</summary>

```text
Wall time: 385.6616 seconds
Output:
```

```text
{"request_id":"wiki-body-04","round":4,"remaining":46,"training_unlocked_round":1,"status":"completed","ppl":944.8385409406483}
```

</details>

**21:31:02.630** · Activity

- Crafting online context predictors
- Implementing cache decoder
- Designing grammar backoff

**21:31:18.299** · Activity

- Evaluating attention heads
- Staging exact time clock
- Designing two-head averaging

**21:31:28.663** · Activity

- Refining hash-based attention
- Designing compressed core DSL

<details>
<summary>21:31:29.054 · Collaborator status</summary>

- main · running
- [induction](Collaborators/induction.md) · completed
- [prior](Collaborators/prior.md) · completed
- [rules](Collaborators/rules.md) · completed

</details>

**21:31:51.677** · Activity

- Designing lexical category templates
- Adding capitalized prototypes
- Tuning logit clipping

**21:32:05.333** · Activity

- Refining token frequency corrections
- Calibrating punctuation transitions

**21:32:16.171** · Activity

- Evaluating topic branch capacity
- Implementing v5 design

<details>
<summary>21:33:45.775 · Call 015 · submit_weights · Round 05</summary>

```json
{
  "request_id": "wiki-body-05",
  "reason": "Replace additive hand rules with smoothed English slot distributions and a reciprocal lexicon with separate detectors for common words. Use bounded hashes and ensemble previous-token pointers, plus separate document and induction reads."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
b=zero_body();E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);n=len(S);I=np.eye(768);m=E.mean(0);Y=E-m;C=Y.T@Y/n;pc=P.T@P/1024;W=np.linalg.inv(C+.014*I);rng=np.random.default_rng(81)
def put(i,k,z):b[f'blocks.{i}.'+k][:]=z
for i in range(3):put(i,'ln1.weight',1);put(i,'ln2.weight',1)
def words(t):return [V['Ġ'+s] for s in t.split() if 'Ġ'+s in V]
u=-2.45*m
def tilt(a,k):
 global u;d=W@a;u+=k*d/(a@d)
for mask,k in [(np.array([s.startswith('Ġ') and len(s)>1 for s in S]),1.4),(np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]),.55)]:tilt(E[mask].mean(0)-E[~mask].mean(0),k)
tilt(E[words('regiment district railway station county album historical died appointed born national season film established league military church village city battle century located northern won served species published')].mean(0)-E[words('really gotta trying want guy guys blog stupid thing stuff myself guess yourself money totally feel awesome pretty believe okay look maybe talk folks anything everyone')] .mean(0),2.2)
lev='''10.8 Ġthe
10.4 Ġ, Ġ.
10.1 Ġof
9.8 Ġand Ġin
9.5 Ġto Ġa
9 Ġwas
8.5 Ġas Ġfor Ġby Ġthat Ġwith
8.2 Ġon Ġis ĠThe Ġat Ġfrom
7.9 Ġhis Ġit Ġan Ġwhich Ġwere Ġhad Ġhe Ġbe Ġare Ġ( Ġ) Ġ@
7.5 Ġnot Ġits Ġtheir Ġor Ġalso Ġone Ġhim Ġbut Ġhas Ġfirst Ġafter Ġthis Ġthey Ġwho ĠHe ĠIt Ġinto Ġout ĠIn Ġduring Ġwhen Ġmore Ġ' Ġ\" Ġ ĊĊ
7.1 Ġher Ġbeen Ġhave Ġother Ġthan Ġtwo Ġsome Ġwould Ġall Ġabout Ġnew ĠA ĠThis Ġthese Ġthem Ġbetween Ġmost Ġonly Ġtime Ġyear Ġyears Ġover Ġshe Ġmade Ġ= Ċ @ - s
6.4 Ġ: Ġ; Ġmay Ġcan Ġmany Ġunder Ġsuch Ġthen Ġboth Ġseveral Ġthrough Ġbefore Ġincluding Ġwhile Ġlater Ġearly Ġfollowing Ġbegan ĠUnited ĠAmerican Ġsecond Ġpart Ġwhere Ġthree Ġwell
4.9 ĠI Ġwe Ġyou Ġmy Ġme Ġyour Ġus Ġ? Ġ!
3.4 . , 's ' : ; / ! ? ( ) \"''';d={V[s]:float(z) for l in lev.splitlines() for z,*ss in [l.split()] for s in ss if s in V};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u
# Output slots with exact lexical members. Capitalized forms emit the corresponding lowercase rule.
lex={};src={};outs={};stage='The A An This These It He She They His Its In On During By After Before As At From When Although While With For Since However Following'.split()
lines='''TH the
AR a an
DT this that these those his its their her each another every some our any such
OF of
TO to
PP in on at by from with for as over under against during through since into near before after between out around until without among
BE was were is are
BI be
BN been being
HV has had have
MD would could did does will can should may must might do
NG not never
CJ and or but
RL who which whether when although while where because if
PR he she they we it I
OB him them themselves himself us me
QT one two three four five six seven both several many more
MO January February March April May June July August September October November December
OP (
CL )
PE . ! ?
CM , ; :
QU \"
AP '
AT @
EQ ='''
for l in lines.splitlines():
 k,ss=l.split(' ',1)
 for i in words(ss):lex[i]=k;src[i]=k
for t in stage:
 if 'Ġ'+t in V:i=V['Ġ'+t];lex[i]='ST';src[i]=lex.get(V.get('Ġ'+t.lower()),'AV')
for k,t in zip('DS AT2 S NL NL2 SP'.split(),['-','@','s','Ċ','ĊĊ','Ġ']):i=V[t];lex[i]=src[i]=k
# open-class morphological prototypes
low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()}
def inf(w,t):return {w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t if t[0] in 'aei' else '',w[:-1]+'i'+t if w.endswith('y') else ''}&low
ve={w for w in low if inf(w,'ed') and inf(w,'ing')};nn={w for w in low if (inf(w,'s') or inf(w,'es')) and not(inf(w,'ly') or inf(w,'ing') or inf(w,'ed'))};ad={w for w in low if inf(w,'ly') and w not in ve};Mset={};
for k,ws in [('N',nn),('V',ve),('J',ad),('PL',{w for s in nn for t in ['s','es'] for w in inf(s,t)}),('ED',{w for s in ve for w in inf(s,'ed')}|set('made said became held left took saw won began went brought wrote fell stood'.split())),('ING',{w for s in ve for w in inf(s,'ing')}),('AV',{w for s in ad for w in inf(s,'ly')})]:Mset[k]=[V['Ġ'+s] for s in ws if 'Ġ'+s in V]
for k,f in [('NM',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('FR',lambda s:s[:1].islower()),('NU',lambda s:s.startswith('Ġ') and s[1:].isdigit())]:Mset[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for z in J['merges']:l,r=z.split();kids.setdefault(l,set()).add(r)
Mset['PX']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'ly','s','ed','ing'})]; Mset['PT']=words('member members part parts series range rest number majority population end beginning version consists example history sort kind battle city north south instead because');Mset['OT']=words('according due similar referred able trying decided attempted began');Mset['LOC']=words('located situated born appeared');Mset['BY']=words('developed designed written released produced directed followed');Mset['SUC']=words('such known served');
# q(slot|class) relative mass, fixed by grammar. Unlisted slot takes a smoothed prior.
base='TH5 AR2 DT2 OF3 TO2 PP6 CJ3 RL1 PR2 OB.4 BE2 BI.25 BN.2 HV.6 MD1 NG.3 N11 PL4 J5 V3 ED4 ING2 AV2 NM12 ST2 NU3 FR8 CM4 PE4 OP1 CL1 SP1 QT1'.split();import re
def unpack(s):return {k:float(v) for t in s for k,v in [re.fullmatch(r'([A-Z]+)([.0-9]+)',t).groups()]}
base=unpack(base); raw='''TH N35 PL12 J20 NM20 ED2 ING3 NU4 AV1 FR1 OP.5
AR N46 J30 NM9 ED3 ING4 AV2 NU3 FR1
DT N38 PL20 J18 NM9 ED3 ING3 BE1 OF1 NU4
OF TH26 AR5 DT6 NM24 N15 PL7 ING6 NU7 OB1 J7
PP TH22 AR5 DT5 NM18 NU12 N12 PL7 J6 ING6 OB2
TO V42 BI8 HV2 TH14 AR4 DT3 NM9 N5 PL3 NU4 J2
CJ TH7 AR4 DT4 PP6 TO3 PR5 NM17 N6 PL4 J10 V6 ED9 AV4 NU4 ING6 BE2
RL PR11 TH10 AR5 DT5 NM8 BE17 MD9 HV3 PP4 ED17 AV2 N4 PL3 V4
PR BE23 HV8 MD12 ED32 V8 AV10 NG2 PP1
OB CM16 PE18 PP23 TO6 CJ9 RL4 ING5 ED2 CL3 FR1 OF2
BE ED27 AR13 TH8 J16 ING10 AV6 NG6 PP5 N3 PL2 NU3 NM3 TO2
BI ED31 J19 AR9 TH5 ING9 AV8 NG4 PP8 NU2 NM2
HV ED46 BN23 TH4 AR4 DT3 N5 PL3 NG4 AV6 TO2
MD V53 BI21 HV11 NG10 AV5
NG V23 BI10 J12 ED14 AV5 AR6 TH4 PP4 NM3 ING5 TO4
N OF14 PP13 TO5 CJ6 RL4 BE5 HV2 MD2 ED4 N5 PL2 NM2 FR3 CM12 PE12 CL2 OP2 ING2 V2
PL PP13 OF9 TO5 CJ6 RL4 BE7 HV3 MD3 ED5 N2 V3 CM12 PE12 CL3 OP2 ING2
J N40 PL18 NM10 J7 ING5 NU3 CJ4 PP3 OF1 TO2 FR2 AV1
V TH13 AR6 DT6 NM7 N8 PL6 TO10 PP13 OF2 RL4 NU3 CM4 PE5 ING3 OB2 AV4
ED TH11 AR6 DT6 NM6 PP19 TO12 N6 PL4 NU3 ING3 AV4 CM5 PE6 OB2 RL3
ING TH16 AR7 DT8 NM7 PP15 TO5 N10 PL6 NU3 AV4 CM6 PE6 OB2 RL1
AV ED20 J18 V12 ING9 TH5 AR4 PP8 AV3 CM8 PE4 PR1 N3
NM NM23 FR15 CM11 PE9 PP8 CJ4 BE4 ED4 RL3 OF4 TO3 NU2 N2 CL3 OP3
NU N15 PL18 CM14 PE6 PP8 CJ5 NM5 CL4 NU6 OF3 TO3 FR5 ED2 OP2
CM CJ14 RL10 PR7 TH8 AR4 DT3 PP11 NM10 ED6 ING7 N3 NU3 AV5 J2
PE ST42 NM33 SP22 OP2 NU2 FR1
OP NM37 NU20 N8 AV4 TH4 FR3 PP3 PE2 ST4 ING2
CL CM22 PE19 PP15 CJ8 TO5 BE5 N3 OF4 RL2 CL2
PX FR98 N1 NM1
FR FR29 NM10 PP8 N5 TH3 AR2 V3 OF3 ED2 J2 CM10 PE9 TO4 CJ5
MO NU67 CM8 PE5 PP8 OF6 TH2
QT PL36 N13 J8 OF15 NM9 ING2 ED2 PP4 PE3
NL ST38 NM37 NU5 N5 J5''';rows={l.split()[0]:unpack(l.split()[1:]) for l in raw.splitlines()};rows['BN']=rows['BE'];F=list(dict.fromkeys(list(lex.values())+list(Mset)));O=len(F); fs={k:i for i,k in enumerate(F)};T=np.zeros((O,O));gauge={'N':.16,'PL':.07,'V':.055,'ED':.065,'J':.085,'ING':.035,'AV':.02,'NM':.25,'FR':.23,'NU':.03};
for k,vals in rows.items():
 r={z:np.log(.055+.945*vals.get(z,0)/sum(vals.values())*sum(base.values())/p) for z,p in base.items()};offset=sum(r.get(z,0)*v for z,v in gauge.items());T[fs[k]]=[(r.get(z,0)-offset if z in base else min(0,-1-offset)) for z in F]
for k,z,s in [('AT','DS',12),('DS','AT2',11),('SP','NL2',15),('NL2','NL',10),('NL2','NL2',9),('NL','EQ',7),('EQ','EQ',5),('EQ','SP',6),('AP','S',11),('PT','OF',4),('OT','TO',4.8),('LOC','PP',2.7),('BY','PP',2.4),('SUC','PP',2.4)]:T[fs[k],fs[z]]+=s
ixs=list(src);ik=[src[i] for i in ixs]+list(Mset);ok=[lex[i] for i in ixs]+list(Mset);M=np.vstack([Y[ixs],*[Y[v].mean(0) for v in Mset.values()]]);D=len(M);Ain=T[[fs[k] for k in ik]];om=np.eye(O)[[fs[k] for k in ok]]
# physical layout: clocks, current and preceding bounded hashes, then slot forecast, then raw payload
st=144+O;ids=np.arange(st,768);ix=np.ix_(ids,ids);cc=C[ix];h=len(ids);sd=53.5;gain=.035
Pc=P-P.mean(1,keepdims=True);pp=Pc+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0];q=np.zeros((2304,768));qb=np.zeros(2304);qb[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;o=np.zeros((768,768));sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
put(0,'qkv.weight',q);put(0,'qkv.bias',qb);put(0,'attn_out.weight',o);ab=-m-P.mean(0);ab[8:10]=[1024,-1024];put(0,'attn_out.bias',ab)
def dual(ids,pos,reg):
 A=np.linalg.inv((C+pos*pc+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros_like(M);o[:,ids]=D;return o
Di=dual(np.arange(10,768),1,.11);Do=dual(ids,0,.10);mi=np.zeros((768,768));mo=np.zeros_like(mi);mb=np.zeros(768);mi[:D]=mi[D:2*D]=7*sd*Di;mb[:D]=-2.25;mb[D:2*D]=-6.1;mo[144:st,:D]=Ain.T*2./3.85;mo[144:st,D:2*D]=-Ain.T*2./3.85
# position-neutral, bounded token fingerprints
_,ep=np.linalg.eigh(pc[ix]+np.ones((h,h)));A=ep[:,:-50];ccp=A.T@cc@A;a,e=np.linalg.eigh(ccp);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs;f=2*D;mi[f:f+64]=mi[f+64:f+128]=sd*3*X;mb[f:f+64]=2.1;mb[f+64:f+128]=-2.1;mo[12:76,f:f+64]=2*np.eye(64);mo[12:76,f+64:f+128]=-2*np.eye(64);ob=np.zeros(768);ob[12:76]=-4.2;put(0,'mlp_in.weight',mi);put(0,'mlp_in.bias',mb);put(0,'mlp_out.weight',mo);put(0,'mlp_out.bias',ob)
q*=0;o*=0;qb*=0
def clock(k,scale):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-scale,scale];q[768+r,j]=sg[j];q[r+1,j]=scale*sg[j];q[768+r+1,8:10]=[1,-1]
for i in range(9):
 k=64*i;clock(k,16);rr=np.linalg.qr(rng.normal(size=(64,48)))[0].T;q[k+16:k+64,12:76]=sd/3.5*rr;q[768+k+16:768+k+64,12:76]=-2.8*sd/3.5*rr;q[1536+k:1600+k,12:76]=sd*np.eye(64);o[80:144,k:k+64]=np.eye(64)/9
put(1,'qkv.weight',q);put(1,'attn_out.weight',o);q*=0;o*=0
# Eight induction heads, four topic heads. Bound the query/key scores with the clipped hashes.
for i in range(8):
 k=64*i;q[k:k+64,12:76]=sd/3.5*2.6*np.eye(64);q[768+k:832+k,80:144]=sd/3.5*np.eye(64)
for i in range(8,12):clock(64*i,.068)
pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=(Y[:,ids]-mu[ids])@A;cp=(Z.T*pr)@Z;del Z
for off,count,Q,cv,s,reg,topic in [(0,512,e,ccp,14.,.012,False),(512,256,np.linalg.eigh(cp)[1],cp,.78,.008,True)]:
 Q=Q[:,-count:];F=A@Q;vv=np.diag(Q.T@cv@Q);amp=s/(vv+reg);amp=amp if topic else amp/np.sum(vv/(vv+reg));sl=slice(1536+off,1536+off+len(vv));q[sl,ids]=sd*F.T
 if topic:qb[sl]=-mu[ids]@F
 o[np.ix_(ids,np.arange(off,off+len(vv)))]=F*(amp/gain)
put(2,'qkv.weight',q);put(2,'qkv.bias',qb);put(2,'attn_out.weight',o);mi*=0;mo*=0;mi[:O,144:st]=sd/2*np.eye(O);mi[O:2*O,144:st]=-sd/2*np.eye(O);mo[:,:O]=Do.T@om*.88/gain;mo[:,O:2*O]=-mo[:,:O];put(2,'mlp_in.weight',mi);put(2,'mlp_out.weight',mo);b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>21:34:17.145 · Return 015 · submit_weights · Completed</summary>

```text
Wall time: 31.3583 seconds
Output:
```

```text
{"request_id":"wiki-body-05","round":5,"remaining":45,"training_unlocked_round":1,"status":"running"}
```

</details>

**21:34:29.327** · Activity

- Drafting a compact grammar DSL

<details>
<summary>21:34:29.353 · Call 016 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-05"
}
```

</details>

<details>
<summary>21:42:09.274 · Return 016 · run_python · Completed</summary>

```text
Wall time: 459.9177 seconds
Output:
```

```text
{"request_id":"wiki-body-05","round":5,"remaining":45,"training_unlocked_round":1,"status":"completed","ppl":1711.1199371740556}
```

</details>

**21:42:30.427** · Activity

- Preparing individual ablation
- Capping common-token boosts
- Calibrating mixture boosts

**21:42:46.739** · Activity

- Tuning prior-weighted ridge
- Deriving rank-limited kernel
- Refining rare-token copy boost

**21:42:59.324** · Activity

- Implement offset-two retrieval
- Building anti-self context keys

**21:43:14.885** · Activity

- Tuning self-match suppression
- Designing contextual keys
- Checking token budget

<details>
<summary>21:43:14.992 · Call 017 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json;v=json.load(open('/work/tokenizer.json'))['model']['vocab'];print([s for s,i in v.items() if s.startswith('Ġ') and i<450])
```

</details>

<details>
<summary>21:43:16.431 · Return 017 · run_python · Completed</summary>

```text
Wall time: 1.4316 seconds
Output:
```

```text
['Ġ', 'Ġt', 'Ġa', 'Ġthe', 'Ġs', 'Ġw', 'Ġo', 'Ġc', 'Ġb', 'Ġf', 'Ġp', 'Ġan', 'Ġto', 'Ġm', 'Ġof', 'Ġin', 'Ġd', 'Ġh', 'Ġand', 'Ġth', 'Ġn', 'Ġl', 'Ġre', 'Ġe', 'Ġbe', 'Ġg', 'ĠT', 'ĠS', 'ĠI', 'ĠA', 'Ġis', 'Ġon', 'Ġthat', 'ĠC', 'Ġfor', 'Ġy', 'Ġu', 'Ġst', 'ĠM', 'Ġhe', 'Ġit', 'Ġyou', 'ĠB', 'Ġwh', 'ĠP', 'Ġwith', 'Ġ1', 'Ġas', 'Ġwe', 'Ġ(', 'ĠD', 'Ġ2', 'Ġ"', 'ĠH', 'Ġcon', 'ĠW', 'ĠR', 'Ġwas', 'Ġr', 'ĠF', 'Ġat', 'ĠThe', 'Ġse', 'Ġpro', 'Ġha', 'Ġare', 'Ġde', 'Ġor', 'ĠN', 'Ġcom', 'ĠG', 'ĠL', 'Ġnot', 'Ġex', 'Ġv', 'ĠE', 'Ġby', 'Ġfrom', 'Ġhave', 'Ġsu', 'Ġsh', 'Ġthis', 'Ġal', 'ĠO', 'Ġch', 'Ġle', 'ĠJ']
```

</details>

**21:43:35.853** · Activity

- Trying architecture 6
- Testing R6 cache-only
- Designing capped logits

**21:43:45.912** · Activity

- Revising projection covariance
- Building unified lexical codebase

### 21:43:45.992 · Progress

The position-clock and cache design brought training PPL below 1,000. A more elaborate grammar table made it worse, so I’m keeping the simpler grammar as the baseline. Next I’ll target a specific error in the cache: copying a common word should usually add less to its logit than copying a rare name.

<details>
<summary>21:45:00.129 · Call 018 · submit_weights · Round 06</summary>

```json
{
  "request_id": "wiki-body-06",
  "reason": "Use bounded predecessor matching and a prior-weighted copy metric so common words cannot get enormous copy boosts. Split readout among induction, a recent cache, and a whole-window topic estimate. Return to compact grammar contrasts."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);n=len(S);m=E.mean(0);Y=E-m;C=Y.T@Y/n;pc=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(280)
def B(i,k):return b['blocks.%d.'%i+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def wd(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return wd(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.45*m
def add(a,v):
 global u;d=W@a;u+=v*d/(a@d)
for mask,k in [(np.array([s.startswith('Ġ') and len(s)>1 for s in S]),1.4),(np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]),.55)]:add(E[mask].mean(0)-E[~mask].mean(0),k)
add(E[ws('regiment district railway county album historical appointed born season film established league military church village battle century located northern served species published')].mean(0)-E[ws('really gotta trying want guy guys blog stupid thing stuff myself guess yourself money totally feel awesome okay talk folks anything everyone')].mean(0),2.0)
levels=['_the','_, _.','_of','_and _in','_to _a','_was','_as _for _by _that _with','_on _is _The _at _from','_his _it _an _which _were _had _he _be _are _( _) _@','_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _\' _" _ ĊĊ','_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s','_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well','_I _we _you _my _me _your _us _? _!',". , 's ' : ; / ! ? ( ) "]
d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in wd(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u
pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=Y-mu;Cp=(Z.T*pr)@Z;del Z
ls='''th the The
ar a an A An
dt this these those his its their her each another every some our any
of of
to to
pp in on at by from with for as over under against during through since into near before after between
be was were is are
bi be been being
hv has had have
md would could did does will can should may must might do
ng not never
cj and or but
rl who which whether that when although while where because if
pr he she they we it He She It They
qt one two three four five six seven many more several
mo January February March April May June July August September October November December
n city place school man group life time year work day government country game band film series station book music army war family land world court month member result problem season town company
v go appear come arrive run play say become leave allow take receive rise decide follow make get report start find enter include create use form win give keep hold represent work join produce fight return meet write establish lose
j good small large big new old different important national modern original early late final first high low great main best public major similar long short strong young common successful political military local recent central popular
vp came went became saw made began left received said gave kept took won wrote thought brought stood fell held
st The He It In She They However A This On During By After As At An His Following With When Although
op (
cl )
pe . ! ?
cm ,
ap '
at @
eq =
part member members part parts series range rest number majority population end beginning version consists lack source form example history sort kind battle city north south instead because
occ according due similar referred able trying decided attempted began
such such known served
born located situated born appeared
done developed designed written released produced directed followed''';cs={k:ws(s) for l in ls.splitlines() for k,s in [l.split(' ',1)]};cs.update({k:wd(s) for k,s in zip('ds at2 cli nl nl2 sp'.split(),['-','@','s','Ċ','ĊĊ','_'])});low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()}
def inf(w,t):return bool({w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t,w[:-1]+'i'+t if w.endswith('y') else ''}&low)
for k,f in [('n',lambda s:inf(s,'s') and not(inf(s,'ing') or inf(s,'ed') or inf(s,'ly'))),('v',lambda s:inf(s,'ed') and inf(s,'ing')),('j',lambda s:inf(s,'ly') or s.endswith(('ous','ive','able','less'))),('pl',lambda s:len(s)>3 and s.endswith('s')),('ed',lambda s:len(s)>3 and s.endswith('ed')),('ing',lambda s:len(s)>4 and s.endswith('ing')),('av',lambda s:len(s)>4 and s.endswith('ly'))]:cs[k]=list(set(cs.get(k,[]))|{V['Ġ'+s] for s in low if f(s)})
for k,f in [('nm',lambda s:s.startswith('Ġ') and s[1:2].isupper()),('fr',lambda s:s[:1].islower()),('nu',lambda s:s.startswith('Ġ') and s[1:].isdigit()),('lo',lambda s:s.startswith('Ġ') and s[1:2].islower())]:cs[k]=[i for i,s in enumerate(S) if f(s)]
kids={}
for s in J['merges']:l,r=s.split();kids.setdefault(l,set()).add(r)
cs['px']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'ly','s','ed','ing'})];K=list(cs);w=len(K);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);T=np.zeros((w,w))
for l in '''th ar dt:th ar dt of to pp be bi hv md cj rl pr pe cm cl sp -4/n pl j 1.6/nm nu ing .7
pp of:th 2.6/ar dt 1.4/nm ing nu mo 1/of to pp be bi hv md pe cm cj -3.8
to:v bi 2.8/th ar 1.4/to of be hv md cm pe -3
be bi:ed 2.2/j ar ing av ng 1.5/be hv md pr cj pe cm -2.7
hv:ed bi 3/ng av 1
md:v bi hv ng 2.7/th of ar md cm pe -3.4
pr:be vp md hv ed 2.6/dt of pr cm pe th -3
rl:be hv pr vp ed th 1
cm:cj rl 2.2/cm pe -4
n pl:of 1.8/pp to be hv pe cm cj 1/th ar dt -1.8
j qt:n pl 1.7/th dt ar of pr be hv cj pe cm -2.6
v vp ed ing:th ar dt pp to 1.25/be hv md vp -1.8
av:j ed v 1.6
pe nl:st 3.9/nm 2/lo of to be hv md cj pe cm -3.2
pe:sp 4.5
op:nm nu 1.4
cl:cm pe 2
mo:nu 3.8
nu:pl cl cm 1
nm:nm ap .9
px:fr 4/lo th ar cm pe -2.5
fr:fr 1.5
at:ds 12
ds:at2 10
ap:cli 11
sp:nl2 14
nl2:nl nl2 8
nl:eq 4
eq:eq sp nm 2.5
part:of 3.8
occ:to 4.4
such born done:pp 2.3'''.splitlines():
 src,ss=l.split(':');
 for r in ss.split('/'):
  *ot,val=r.split();T[np.ix_([K.index(x) for x in src.split()],[K.index(x) for x in ot])]+=float(val)
# clock and analysis spaces
st=144+w;ids=np.arange(st,768);ix=np.ix_(ids,ids);cc=C[ix];h=len(ids);sd=53.5;gain=.035
Pc=P-P.mean(1,keepdims=True);pp=Pc+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ids,c):
 A=np.linalg.inv((c+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+.12*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros_like(M);o[:,ids]=D;return o
Di=dual(np.arange(10,768),C+pc);Do=dual(ids,.75*C+.25*Cp);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:w]=mi[w:2*w]=6*sd*Di;mb[:w]=-1.6;mb[w:2*w]=-5.5;mo[144:st,:w]=T.T*2/3.9;mo[144:st,w:2*w]=-T.T*2/3.9
_,ep=np.linalg.eigh(pc[ix]+np.ones((h,h)));A=ep[:,:-50];ccp=A.T@cc@A;a,e=np.linalg.eigh(ccp);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs;f=2*w;mi[f:f+64]=mi[f+64:f+128]=sd*3*X;mb[f:f+64]=2.1;mb[f+64:f+128]=-2.1;mo[12:76,f:f+64]=2*np.eye(64);mo[12:76,f+64:f+128]=-2*np.eye(64);B(0,'mlp_out.bias')[12:76]=-4.2
q=B(1,'qkv.weight');o=B(1,'attn_out.weight');
def clk(k,sc):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-sc,sc];q[768+r,j]=sg[j];q[r+1,j]=sc*sg[j];q[768+r+1,8:10]=[1,-1]
for i in range(8):
 k=64*i;clk(k,16);rr=np.linalg.qr(rng.normal(size=(64,48)))[0].T;q[k+16:k+64,12:76]=sd/3.5*rr;q[768+k+16:768+k+64,12:76]=-2.8*sd/3.5*rr;q[1536+k:1600+k,12:76]=sd*np.eye(64);o[80:144,k:k+64]=np.eye(64)/8
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight')
for i in range(8):
 k=64*i;q[k:k+64,12:76]=sd/3.5*2*np.eye(64);q[768+k:832+k,80:144]=sd/3.5*np.eye(64)
for i in range(8,12):clk(64*i,.08 if i<10 else .01)
# Sharpen the measured rarity response through a prior-moment metric and shrink common directions.
cp=A.T@Cp[ix]@A
for off,cnt,cv,strength,reg,topic in [(0,512,.62*ccp+.38*cp,10,.012,0),(512,256,cp,.84,.007,1)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=strength/(v+reg)
 if not topic:amp/=np.sum(np.diag(Q.T@ccp@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,ids]=sd*F.T
 if topic:qb[sl]=-mu[ids]@F
 o[np.ix_(ids,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mi[:w,144:st]=sd/2*np.eye(w);mi[w:2*w,144:st]=-sd/2*np.eye(w);mo[:,:w]=Do.T*1.05/gain;mo[:,w:2*w]=-mo[:,:w];b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>21:45:29.728 · Return 018 · submit_weights · Completed</summary>

```text
Wall time: 29.5950 seconds
Output:
```

```text
{"request_id":"wiki-body-06","round":6,"remaining":44,"training_unlocked_round":1,"status":"running"}
```

</details>

**21:45:53.138** · Activity

- Preparing a compact template
- Estimating adaptive logit gains
- Tuning repeated-token gains

**21:46:07.920** · Activity

- Exploring frequency-based cache weighting
- Designing frequency gating
- Evaluating topic lookup

**21:46:17.771** · Activity

- Implementing POS-conditioned attention
- Checking time budget

<details>
<summary>21:46:17.919 · Call 019 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-06"
}
```

</details>

<details>
<summary>21:53:32.035 · Return 019 · run_python · Completed</summary>

```text
Wall time: 434.1117 seconds
Output:
```

```text
{"request_id":"wiki-body-06","round":6,"remaining":44,"training_unlocked_round":1,"status":"completed","ppl":1171.8049024330458}
```

</details>

**21:53:54.105** · Activity

- Isolating covariance effects
- Building compressed source
- Tuning copy and grammar

<details>
<summary>21:53:54.197 · Call 020 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import json,numpy as np
E=np.load('/data/wte.npy');P=np.load('/data/wpe.npy');print(np.percentile(E.std(0),[0,1,10,25,50,75,90,99,100]));print(P[0].std(),P[1:].std(1).mean())
```

</details>

<details>
<summary>21:53:56.439 · Return 020 · run_python · Completed</summary>

```text
Wall time: 2.2369 seconds
Output:
```

```text
[0.0008439  0.05093654 0.10525343 0.11779376 0.12698551 0.13107159
 0.13561718 0.14482318 0.20347241]
0.35631338 0.12202576
```

</details>

**21:54:17.894** · Activity

- Considering residual subspace separation
- Designing cache-code lanes
- Designing readout reservoirs

**21:54:35.915** · Activity

- Storing source activations
- Estimating class mixtures
- Weighting exact token matches

**21:54:48.120** · Activity

- Adding grammar head
- Designing compact model
- Defining grammar slots

**21:55:06.618** · Activity

- Sizing class storage
- Designing cache readout
- Calibrating outcome-bin readout

**21:55:22.337** · Activity

- Tuning GELU clipping
- Refining logit mixing
- Debiasing semantic-copy boosts

**21:55:28.430** · Activity

- Implementing topical cache
- Implementing r7

<details>
<summary>21:56:28.840 · Call 021 · submit_weights · Round 07</summary>

```json
{
  "request_id": "wiki-body-07",
  "reason": "Introduce a causal empirical successor-slot memory: separate pointers pool past lexical/syntax outcomes after matching predecessors, then a fixed concave readout maps their mass to logit corrections. Center rare-word copies away from frequent anchor directions."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model']['vocab'];S=sorted(V,key=V.get);Y=E-E.mean(0);m=E.mean(0);C=Y.T@Y/len(Y);pc=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(823)
def B(i,k):return b['blocks.%d.'%i+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def wd(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return wd(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.55*m
def tilt(a,k):
 global u;z=W@a;u+=k*z/(z@a)
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);tilt(E[sp].mean(0)-E[~sp].mean(0),1.5);tilt(E[cap].mean(0)-E[~cap].mean(0),.5);tilt(E[ws('regiment district railway county historical appointed born season film established league military church village battle century located served species published')].mean(0)-E[ws('really trying want guy guys blog stupid thing stuff myself guess yourself totally feel awesome okay talk folks anything everyone')].mean(0),2.1)
levels=['_the','_, _.','_of','_and _in','_to _a','_was','_as _for _by _that _with','_on _is _The _at _from','_his _it _an _which _were _had _he _be _are _( _) _@',"_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ",'_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s','_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well','_I _we _you _my _me _your _us _? _!',". , 's ' : ; / ! ? ( )"]
d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in wd(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u;pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=Y-mu;cp=(Z.T*pr)@Z;del Z
# Lower-case tags are literal word classes, uppercase macros are source/target sets
sing='the a an of to in on at by from with for as was were is are be been has had have and or but it he they not his which that one The He It In'.split();cs={k:ws(k) for k in sing};ls='''dt this these those its their her each another every some our any
pp over under against during through into near before after between without among within
md would could did does will can should may must might do
rl who whether when although while where because if
pr she we I
qt two three four five six seven many more several
mo January February March April May June July August September October November December
st She They However A This On During By After As At An His Following With When Although
vp came went became saw made began left received said gave kept took won wrote thought brought stood fell held
op (
cl )
pe .
cm ,
qu \"
ap '
atmark @
eq =
part member members part parts range rest number majority population end beginning version consists example history kind battle city north south instead because
occ according due similar referred able trying decided attempted began
such such known served
born located situated born appeared
done developed designed written released produced directed followed''';cs.update({k:ws(s) for l in ls.splitlines() for k,s in [l.split(' ',1)]});cs.update({k:wd(s) for k,s in zip('ds at2 cli nl nl2 sp'.split(),['-','@','s','Ċ','ĊĊ','_'])});baseN=len(cs);low={s[1:] for s in S if s.startswith('Ġ') and s[1:].isascii() and s[1:].isalpha() and s[1:].islower()}
def inf(w,t):return bool({w+t,w[:-1]+t if w.endswith('e') else '',w+w[-1]+t,w[:-1]+'i'+t if w.endswith('y') else ''}&low)
for k,f in [('n',lambda s:inf(s,'s') and not(inf(s,'ing') or inf(s,'ed') or inf(s,'ly'))),('v',lambda s:inf(s,'ed') and inf(s,'ing')),('j',lambda s:inf(s,'ly') or s.endswith(('ous','ive','able','less'))),('pl',lambda s:len(s)>3 and s.endswith('s')),('ed',lambda s:len(s)>3 and s.endswith('ed')),('ing',lambda s:len(s)>4 and s.endswith('ing')),('av',lambda s:len(s)>4 and s.endswith('ly'))]:cs[k]=[V['Ġ'+s] for s in sorted(low) if f(s)]
cs.update(nm=np.where(cap)[0],fr=[i for i,s in enumerate(S) if s[:1].islower()],nu=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isdigit()],lo=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:2].islower()]);K=list(cs);w=len(K);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);T=np.zeros((w,w));macro={'D':'the a an dt his The','P':'in on at by from with for as pp In','BE':'was were is are be been','HJ':'has had have','CJ':'and or but','SJ':'rl which that','PR':'he it they pr He It','ST':'st He It In The','N':'n pl','V':'v ed vp ing'}
def group(ss):return [K.index(k) for t in ss.split() for k in macro.get(t,t).split()]
for l in '''D:D of to P BE HJ md CJ SJ PR pe cm cl sp -4/n pl j 1.6/nm nu ing .7
P of:the 2.6/a an dt his 1.3/nm ing nu mo 1/of to P BE HJ md pe cm CJ -3.4
to:v be have 2.8/the 1.5/to of was is md cm pe -3
BE:ed 2.2/j a an ing av not 1.5/BE HJ md PR CJ pe cm -2.5
HJ:ed been 3/not av 1
md:v be have not 2.8/D of md cm pe -3.2
PR:was were is are vp md HJ ed 2.6/D of PR cm pe -3
SJ:BE HJ PR vp ed the 1
cm:CJ SJ 2.3/cm pe -4
N:of 1.8/P to BE HJ pe cm CJ 1/D -1.7
j qt:n pl 1.7/D of PR BE HJ CJ pe cm -2.5
V:D P to 1.2/BE HJ md vp -1.6
av:j ed v 1.6
pe nl:ST 3.9/nm 1.8/lo of to was were is HJ md CJ pe cm -2.8
pe:sp 4.5
op:nm nu 1.4
cl:cm pe 2
mo:nu 4
nu:pl cl cm 1
nm:nm ap .9
fr:fr 1.7
atmark:ds 12
ds:at2 11
ap:cli 11
sp:nl2 14
nl2:nl nl2 9
nl:eq 4
eq:eq sp nm 3
part:of 4
occ:to 4.5
such:as 4
born:in 3.8
done:by 3.1'''.splitlines():
 src,ss=l.split(':');
 for r in ss.split('/'):
  dest,val=r.rsplit(' ',1);T[np.ix_(group(src),group(dest))]+=float(val)
# current/previous lexical class summaries, previous token hash, empirical posterior, untouched token features
p0=76;p1=p0+w;p2=p1+32;st=p2+w;ids=np.arange(st,768);ix=np.ix_(ids,ids);cc=C[ix];h=len(ids);sd=53.5;gain=.032
pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v0=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v0-=v0.mean();v0/=v0@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v0;q[1536:1600]=.38*v0;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ids,c):
 A=np.linalg.inv((c+.012*I)[np.ix_(ids,ids)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=M[:,ids]@A;z=g@M[:,ids].T;D=np.linalg.solve(z+.095*np.diag(np.diag(z)),g);D/=np.sum(D*M[:,ids],1)[:,None];o=np.zeros_like(M);o[:,ids]=D;return o
Di=dual(np.arange(10,768),C+pc);Do=dual(ids,C+.10*cp);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:w]=mi[w:2*w]=9*sd*Di;mb[:w]=-2.85;mb[w:2*w]=-7.8;mo[p0:p1,:w]=3*np.eye(w)/4.95;mo[p0:p1,w:2*w]=-3*np.eye(w)/4.95
_,ep=np.linalg.eigh(pc[ix]+np.ones((h,h)));A=ep[:,:-42];ccp=A.T@cc@A;a,e=np.linalg.eigh(ccp);rot=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xs=((rot.T/np.sqrt(a+.002))@e.T)@A.T;xs/=np.sqrt(np.sum((xs@cc)*xs,1))[:,None];X=np.zeros((64,768));X[:,ids]=xs;rr=rng.choice([-1.,1.],size=(32,w));G=rr.copy()
for ii,(k,ls) in enumerate(macro.items()):
 for j in group(k):G[:,j]=.55*G[:,j]+.8*rr[:,ii]
q=B(1,'qkv.weight');o=B(1,'attn_out.weight');
def clk(k,sc):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-sc,sc];q[768+r,j]=sg[j];q[r+1,j]=sc*sg[j];q[768+r+1,8:10]=[1,-1]
for i in range(6):
 k=64*i;clk(k,14);ri=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*ri;q[768+k+16:768+k+64]=-2.6*sd*ri
 if i<4:q[1536+k:1600+k]=sd*X;o[12:76,k:k+64]=3*np.eye(64)/4
 else:q[1536+k:1568+k,p0:p1]=sd/3*G;o[p1:p2,k:k+32]=1.5*np.eye(32)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight');
for i in range(12):
 k=64*i
 if i<6 or i in [8,9]:q[k:k+64]=sd*1.65*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif i<8:clk(k,.07)
 else:q[k:k+32,p0:p1]=sd/3*1.55*G;q[768+k:800+k,p1:p2]=sd/3*np.eye(32)
# Split readouts: continuous lexical copy, topical mean, and the empirical class posterior.
cp2=A.T@cp[ix]@A
for off,cnt,cv,strength,reg,topic in [(0,384,.5*ccp+.5*cp2,12,.007,0),(384,128,cp2,.98,.007,1)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=strength/(v+reg)
 if not topic:amp/=np.sum(np.diag(Q.T@ccp@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,ids]=sd*F.T
 if topic:qb[sl]=-mu[ids]@F
 dec=F*(amp/gain)
 if not topic:
  yy=Y[list(d)[:65],:][:,ids];dec-=yy.T@np.linalg.solve(yy@yy.T+np.eye(len(yy))*1.3,yy@dec)
 o[np.ix_(ids,np.arange(off,off+len(v)))]=dec
for off,wt in [(512,.52),(640,.48)]:q[1536+off:1536+off+w,p0:p1]=sd/3*np.eye(w);o[p2:st,off:off+w]=18*wt*np.eye(w)
# Final slot posterior log transform implemented as a concave piecewise-linear GELU spline.
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mb=B(2,'mlp_in.bias');mi[:w,p0:p1]=sd/3*np.eye(w);mi[w:2*w,p0:p1]=-sd/3*np.eye(w);mo[:,:w]=Do.T@T.T*.76/gain;mo[:,w:2*w]=-mo[:,:w];f=2*w;ob=np.zeros(768)
for i,ii in enumerate(cs.values()):
 prob=np.clip(pr[ii].sum(),.006,.16);v=.70 if i<baseN else .32
 # prior mass, then observed excess mass against that background
 grid=np.array([0,.035,.13,.4,1.]);y=np.log1p(grid/(1.5*prob));sl=np.diff(y)/np.diff(grid);sl=np.diff(np.r_[0.,sl,0.]);ob-=v*Do[i]*np.log(1+1/1.5)/gain
 for a,coef in zip(grid,sl):
  mi[f,p2+i]=sd/18*55;mb[f]=-55*(a+.012);mo[:,f]=Do[i]*v*coef/(55*gain);f+=1
B(2,'mlp_out.bias')[:]=ob;b['ln_f.weight'][ids]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>21:56:58.351 · Return 021 · submit_weights · Completed</summary>

```text
Wall time: 29.5022 seconds
Output:
```

```text
{"request_id":"wiki-body-07","round":7,"remaining":43,"training_unlocked_round":1,"status":"running"}
```

</details>

**21:57:23.496** · Activity

- Inspecting high perplexity
- Developing full-space readout
- Assessing further tuning

**21:57:36.814** · Activity

- Hand-authoring stopword target sets
- Drafting collocation targets

<details>
<summary>21:57:37.230 · Call 022 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-07"
}
```

</details>

<details>
<summary>22:04:31.080 · Return 022 · run_python · Completed</summary>

```text
Wall time: 413.8459 seconds
Output:
```

```text
{"request_id":"wiki-body-07","round":7,"remaining":43,"training_unlocked_round":1,"status":"completed","ppl":1913.5550041117724}
```

</details>

**22:04:56.516** · Activity

- Preparing calibration baseline
- Building dual-summary baseline
- Designing fixed-point state

**22:05:12.600** · Activity

- Implementing novelty weighting
- Refining sentinel novelty
- Testing phase-code novelty

**22:05:29.108** · Activity

- Refining null-logit calibration
- Tuning novelty-weighted attention

**22:05:32.121** · Activity

- Submitting the R8 trial

<details>
<summary>22:06:26.516 · Call 023 · submit_weights · Round 08</summary>

```json
{
  "request_id": "wiki-body-08",
  "reason": "Test a simpler two-cache design: a broad lexical memory selected by predicted successor type, and a softer exact induction memory. Use the full lexical value bandwidth and temper the grammar shifts."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model']['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(81)
def B(i,k):return b[f'blocks.{i}.'+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def ids(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return ids(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.4*m;sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);
for a,k in [(E[sp].mean(0)-E[~sp].mean(0),1.6),(E[cap].mean(0)-E[~cap].mean(0),.65),(E[ws('regiment district county appointed born film military church village battle century station released established species northern')].mean(0)-E[ws('really trying want guys blog stupid stuff myself guess totally feel awesome okay talk folks anything')].mean(0),2.2)]:d=W@a;u+=k*d/(a@d)
levels="_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , 's ' : ; / ! ? ( )".split('|');d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in ids(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u;pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=Y-mu;cp=(Z.T*pr)@Z;del Z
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
s=80+w;idx=np.arange(s,768);ix=np.ix_(idx,idx);h=len(idx);sd=53.5;gain=.04;pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v;q[1536:1600]=.38*v;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ix,c):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();D=M[:,ix]@A;z=D@M[:,ix].T;D=np.linalg.solve(z+.10*np.diag(z.diagonal()),D);D/=np.sum(D*M[:,ix],1)[:,None];a=np.zeros_like(M);a[:,ix]=D;return a
D=dual(np.arange(10,768),C+p);O=dual(idx,C);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:w]=mi[w:2*w]=6*sd*D;mb[:w]=-1.65;mb[w:2*w]=-5.55;mo[80:s,:w]=T.T*3/3.9;mo[80:s,w:2*w]=-T.T*3/3.9
_,ep=np.linalg.eigh(p[ix]+np.ones((h,h)));A=ep[:,:-56];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];X=np.zeros((64,768));xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X[:,idx]=xx
q=B(1,'qkv.weight');o=B(1,'attn_out.weight');
def clk(k,n):
 for j in range(8):r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
for i in range(3):
 k=i*64;clk(k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;o[12:76,k:k+64]=np.eye(64)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight');
for i in range(6):k=i*64;q[k:k+64]=sd*1.7*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
# syntactically conditioned topic cache scores O.T@forecast against frozen past words plus slow decay
# Use truncated principal axes of the class-to-logit rule map.
U,_,_=np.linalg.svd(O[:,idx]@A,full_matrices=False);F=U[:,:32]
for i in range(6,12):
 k=64*i;clk(k,.054);q[k+16:k+48,80:s]=sd/3*1.4*F.T;q[768+k+16:768+k+48,idx]=sd*(F.T@O[:,idx]@A@A.T)
for off,cnt,cv,g,reg,top in [(0,384,.83*cc+.17*c2,8.5,.013,False),(384,384,c2,1.25,.006,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,idx]=sd*F.T
 if top:qb[sl]=-mu[idx]@F
 o[np.ix_(idx,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mi[:w,80:s]=sd/3*np.eye(w);mi[w:2*w,80:s]=-sd/3*np.eye(w);mo[:,:w]=O.T*.85/gain;mo[:,w:2*w]=-mo[:,:w];b['ln_f.weight'][idx]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>22:06:50.250 · Return 023 · submit_weights · Completed</summary>

```text
Wall time: 23.7268 seconds
Output:
```

```text
{"request_id":"wiki-body-08","round":8,"remaining":42,"training_unlocked_round":1,"status":"running"}
```

</details>

**22:07:17.401** · Activity

- Deriving predecessor selection
- Refining clock-based induction
- Calculating stable quadratic scores

**22:07:27.801** · Activity

- Designing local sinusoidal coding
- Evaluating periodic feature coding

**22:07:43.757** · Activity

- Building a GELU basis
- Designing localized GELU bumps
- Testing threshold bin-splits

**22:07:56.574** · Activity

- Deriving exponential moments
- Designing anti-self kernels

**22:08:00.934** · Activity

- Designing the scoring mixture

<details>
<summary>22:08:00.975 · Call 024 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-08"
}
```

</details>

<details>
<summary>22:14:51.531 · Return 024 · run_python · Completed</summary>

```text
Wall time: 410.5530 seconds
Output:
```

```text
{"request_id":"wiki-body-08","round":8,"remaining":42,"training_unlocked_round":1,"status":"completed","ppl":2292666.5254718727}
```

</details>

**22:15:15.381** · Activity

- Analyzing R8 topic skew
- Damping topic burstiness
- Normalizing hidden predictions

**22:15:31.526** · Activity

- Erasing attention-out carriers
- Capping whitened output
- Deriving norm-dependent gain

**22:15:48.535** · Activity

- Calibrating the copy cap
- Tuning B2 clock scaling
- Setting B2 MI weights

**22:15:59.268** · Activity

- Designing a compact prior
- Designing a novelty head

**22:16:16.633** · Activity

- Refining novelty sentinel
- Refining novelty scoring
- Assessing rare-shift centering

**22:16:20.439** · Activity

- Preparing compact code

<details>
<summary>22:17:18.357 · Call 025 · submit_weights · Round 09</summary>

```json
{
  "request_id": "wiki-body-09",
  "reason": "Add causal novelty weighting to the topic memory: sentinel-versus-identity attention discounts repeated observations. Bound the overall correction using the final LayerNorm, instead of trusting an unbounded cache logit offset."
}
```

`source`

```python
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
```

</details>

<details>
<summary>22:17:48.443 · Return 025 · submit_weights · Completed</summary>

```text
Wall time: 30.0727 seconds
Output:
```

```text
{"request_id":"wiki-body-09","round":9,"remaining":41,"training_unlocked_round":1,"status":"running"}
```

</details>

**22:17:56.023** · Activity

- Checking trial progress

<details>
<summary>22:17:56.062 · Call 026 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-09"
}
```

</details>

<details>
<summary>22:25:36.055 · Return 026 · run_python · Completed</summary>

```text
Wall time: 459.9859 seconds
Output:
```

```text
{"request_id":"wiki-body-09","round":9,"remaining":41,"training_unlocked_round":1,"status":"completed","ppl":1831.0059699757717}
```

</details>

**22:26:00.450** · Activity

- Calculating static PPL
- Designing rank-based prior
- Designing MLP category use

**22:26:10.563** · Activity

- Designing prototype grammar
- Testing R4 ablations

<details>
<summary>22:26:16.850 · Call 027 · submit_weights · Round 10</summary>

```json
{
  "request_id": "wiki-body-10",
  "reason": "Ablate the dynamic branches to measure the fixed unigram prior separately; this checks whether further effort belongs in the prior or the context mechanisms."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model']['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);W=np.linalg.inv(C+.014*np.eye(768));b=zero_body();u=-2.45*m
def ids(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return ids(' '.join('_'+t for t in s.split()))
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);
for a,k in [(E[sp].mean(0)-E[~sp].mean(0),1.4),(E[cap].mean(0)-E[~cap].mean(0),.55),(E[ws('regiment district county appointed born film military church village battle century station released established species northern')].mean(0)-E[ws('really trying want guys blog stupid stuff myself guess totally feel awesome okay talk folks anything')].mean(0),2.2)]:d=W@a;u+=k*d/(a@d)
levels="_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , 's ' : ; / ! ? ( )".split('|');d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in ids(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u;save_body(b,'body.f32')
```

</details>

<details>
<summary>22:26:31.556 · Return 027 · submit_weights · Completed</summary>

```text
Wall time: 14.6970 seconds
Output:
```

```text
{"request_id":"wiki-body-10","round":10,"remaining":40,"training_unlocked_round":1,"status":"running"}
```

</details>

**22:26:57.773** · Activity

- Designing token hash bins
- Diagnosing anchor overcounts

**22:27:10.378** · Activity

- Designing prefix classifier
- Adding prefix detectors
- Deriving tokenizer priors

**22:27:21.298** · Activity

- Improving NL2 token transitions
- Inspecting output directions

<details>
<summary>22:27:21.367 · Call 028 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-10"
}
```

</details>

<details>
<summary>22:34:12.127 · Return 028 · run_python · Completed</summary>

```text
Wall time: 410.7523 seconds
Output:
```

```text
{"request_id":"wiki-body-10","round":10,"remaining":40,"training_unlocked_round":1,"status":"completed","ppl":3090.198106477713}
```

</details>

**22:34:33.392** · Activity

- Building improved grammar baseline
- Building R11 bigram grammar
- Designing classwise readout biases

**22:34:45.725** · Activity

- Tuning conditional logit shifts
- Designing exact word detectors
- Refining group word detectors

**22:35:02.335** · Activity

- Designing full 747-dim layout
- Implementing B1 lagged summary

**22:35:15.433** · Activity

- Tuning the query signature
- Refining prefix token shift

<details>
<summary>22:36:22.027 · Call 029 · submit_weights · Round 11</summary>

```json
{
  "request_id": "wiki-body-11",
  "reason": "Try a cleaner full-width lexical readout and exact-word detectors for closed classes, with a joint predecessor and trailing-neighborhood match for repeated phrases. Include a BPE merge-derived prefix class."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(81)
def B(i,k):return b[f'blocks.{i}.'+k]
for i in range(3):B(i,'ln1.weight')[:]=1;B(i,'ln2.weight')[:]=1
def ids(s):return [V[t.replace('_','Ġ')] for t in s.split() if t.replace('_','Ġ') in V]
def ws(s):return ids(' '.join('_'+t for t in s.split()))
W=np.linalg.inv(C+.014*I);u=-2.45*m;sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);
for a,k in [(E[sp].mean(0)-E[~sp].mean(0),1.45),(E[cap].mean(0)-E[~cap].mean(0),.55),(E[ws('regiment district county appointed born film military church village battle century station released established species northern')].mean(0)-E[ws('really trying want guys blog stupid stuff myself guess totally feel awesome okay talk folks anything')].mean(0),2.2)]:d=W@a;u+=k*d/(a@d)
levels="_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , 's ' : ; / ! ? ( )".split('|');d={i:g for s,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for i in ids(s)};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);b['ln_f.bias'][:]=u;pr=Y@u;pr=np.exp(pr-pr.max());pr/=pr.sum();mu=pr@Y;Z=Y-mu;cp=(Z.T*pr)@Z;del Z
ls="th the|ar a an|dt this these those his its their her each every another|of of|to to|pp in on at from by for with as over under during into after before between against|be was were is are|bi be been being|hv had has have|md could would can will should may did does|ng not never|cj and or but|rl who which whether that when while where because if|pr he she it they we|mo January February March April May June July August September October November December|st The He She In They It A At On However This During After By His With When As Although|past made went became began saw gave left won held wrote took stood kept brought|co ,|pe .|op (|cl )|at @|ap '|eq =|part part member members number end version majority population series range one group kind because instead|occ according due similar referred able tried trying decided|born born located situated appeared|done designed written directed produced developed|new New|yrk York Zealand Jersey|un United|us States Kingdom";cs={k:ws(s) for line in ls.split('|') for k,s in [line.split(' ',1)]};cs.update({k:ids(s) for k,s in zip('ds at2 cli nl nl2 sp'.split(),['-','@','s','Ċ','ĊĊ','_'])});low=[s[1:] for s in S if s.startswith('Ġ') and s[1:].isalpha() and s[1:].islower()];ls=set(low)
for k,fn in [('n',lambda t:t+'s' in ls and t+'ing' not in ls and t+'ed' not in ls),('v',lambda t:(t+'ed' in ls or t+'d' in ls) and (t+'ing' in ls or t[:-1]+'ing' in ls)),('j',lambda t:t+'ly' in ls or t.endswith(('ous','ive','able'))),('pl',lambda t:len(t)>3 and t.endswith('s')),('ed',lambda t:t.endswith('ed')),('ing',lambda t:t.endswith('ing')),('av',lambda t:t.endswith('ly'))]:cs[k]=[V['Ġ'+t] for t in low if fn(t)]
cs.update(nm=np.where(cap)[0],fr=[i for i,s in enumerate(S) if s[:1].islower()],nu=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isdigit()],lo=[V['Ġ'+t] for t in low]);kids={};ff=np.ones(len(E));rk=np.maximum(np.arange(len(E))-250,6)
for j,g in enumerate(J['merges'],256):
 l,r=g.split();kids.setdefault(l,set()).add(r);ff[V[l]]-=rk[V[l]]/rk[j];ff[V[r]]-=rk[V[r]]/rk[j]
cs['px']=[i for i,s in enumerate(S) if s.startswith('Ġ') and s[1:].isalpha() and len(kids.get(s,()))>=max(4,len(s)-1) and not(kids[s]&{'ly','s','ed','ing'}) and ff[i]<.30];K=list(cs);w=len(K);M=np.stack([Y[ii].mean(0) for ii in cs.values()]);T=np.zeros((w,w));
for l in '''th ar dt:th ar dt of to pp be bi hv md cj rl pr pe co cl sp -4.5/n pl j 1.6/nm nu ing .8
pp of:th 2.6/ar dt 1.4/nm nu mo 1/of to pp be bi hv md pe co cj -3.7
to:v bi 2.9/th ar 1.4/to of be hv md co pe -3
be bi:ed 2.4/j ar ing av ng 1.5/be hv md pr cj pe co -2.7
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
fr:fr 1.5
px:fr 4.2/lo th ar co pe -2.4
at:ds 12
ds:at2 11
ap:cli 11
sp:nl2 14
nl2:nl nl2 9
nl:eq 4
eq:eq sp nm 3
part:of 4
occ:to 4.5
born done:pp 2.3
new:yrk 5
un:us 6'''.splitlines():
 ss,rs=l.split(':');
 for r in rs.split('/'):
  tt,v=r.rsplit(' ',1);T[np.ix_([K.index(t) for t in ss.split()],[K.index(t) for t in tt.split()])]+=float(v)
# lexical detectors share emission rows but have individual reciprocal input vectors
lex={};non=[]
for k,ii in cs.items():
 if k in 'st n v j pl ed ing av nm fr nu lo px'.split():non.append(k);continue
 for i in ii:
  lex[i]=k
  if len(S[i])>1 and S[i][0]=='Ġ' and S[i][1:].islower() and ('Ġ'+S[i][1:].capitalize()) in V:lex[V['Ġ'+S[i][1:].capitalize()]]=k
Ma=np.vstack([Y[list(lex)],M[[K.index(k) for k in non]]]);Ta=T[[K.index(k) for k in list(lex.values())+non]];n=len(Ma);s=112+w;idx=np.arange(s,768);ix=np.ix_(idx,idx);h=len(idx);sd=53.5;gain=.035;pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];q=B(0,'qkv.weight');qb=B(0,'qkv.bias');qb[0]=8;q[768]=6.5*.38*v;q[1536:1600]=.38*v;o=B(0,'attn_out.weight');sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):qb[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);o[j,8*j:8*j+8]=sg[j]*850/8
ab=-m-P.mean(0);ab[8:10]=[1024,-1024];B(0,'attn_out.bias')[:]=ab

def dual(ix,c,m):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();D=m[:,ix]@A;z=D@m[:,ix].T;D=np.linalg.solve(z+.10*np.diag(z.diagonal()),D);D/=np.sum(D*m[:,ix],1)[:,None];a=np.zeros_like(m);a[:,ix]=D;return a
D=dual(np.arange(10,768),C+p,Ma);O=dual(np.arange(10,768),C,M);mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[:n]=mi[n:2*n]=8*sd*D;mb[:n]=-3.15;mb[n:2*n]=-6.95;mo[112:s,:n]=Ta.T*3/3.80;mo[112:s,n:2*n]=-Ta.T*3/3.80
_,ep=np.linalg.eigh(p[ix]+np.ones((h,h)));A=ep[:,:-54];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];X=np.zeros((64,768));xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X[:,idx]=xx
q=B(1,'qkv.weight');o=B(1,'attn_out.weight');
def clk(k,n):
 for j in range(8):r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
for i in range(3):
 k=i*64;clk(k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;o[12:76,k:k+64]=np.eye(64)
clk(192,2.1);q[1728:1760]=sd*X[:32];o[80:112,192:224]=np.eye(32)*3
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');o=B(2,'attn_out.weight');
for i in range(8):
 k=64*i
 if i<4:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 else:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:768+k+40,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[768+k+40:832+k,80:104]=sd/3*7*np.eye(24);q[768+k+40:832+k]-=sd*7*.32*X[:24];q[768+k+40:832+k,12:36]-=sd/3*7*.22*np.eye(24)
for i in range(8,12):clk(64*i,.056)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,11,.012,False),(512,256,c2,.48,.007,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,idx]=sd*F.T
 if top:qb[sl]=-mu[idx]@F
 o[np.ix_(idx,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mo=B(2,'mlp_out.weight');mi[:w,112:s]=sd/3*np.eye(w);mi[w:2*w,112:s]=-sd/3*np.eye(w);mo[:,:w]=O.T*.98/gain;mo[112:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>22:36:52.822 · Return 029 · submit_weights · Completed</summary>

```text
Wall time: 30.7845 seconds
Output:
```

```text
{"request_id":"wiki-body-11","round":11,"remaining":39,"training_unlocked_round":1,"status":"running"}
```

</details>

**22:37:04.971** · Activity

- Estimating class priors

<details>
<summary>22:37:18.114 · Call 030 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json
E=np.load('/data/wte.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model']['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);W=np.linalg.inv(C+.014*np.eye(768));u=-2.45*m
def ws(s):return [V['Ġ'+t] for t in s.split() if 'Ġ'+t in V]
sp=np.array([s.startswith('Ġ') and len(s)>1 for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);
for a,k in [(E[sp].mean(0)-E[~sp].mean(0),1.4),(E[cap].mean(0)-E[~cap].mean(0),.55),(E[ws('regiment district county appointed born film military church village battle century station released established species northern')].mean(0)-E[ws('really trying want guys blog stupid stuff myself guess totally feel awesome okay talk folks anything')].mean(0),2.2)]:d=W@a;u+=k*d/(a@d)
levels="_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _' _\" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , 's ' : ; / ! ? ( )".split('|');d={V[s.replace('_','Ġ')]:g for ss,g in zip(levels,[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]) for s in ss.split() if s.replace('_','Ġ') in V};a=Y[list(d)];z=W@a.T;u+=z@np.linalg.solve(a@z,list(d.values())-a@u);p=Y@u;p=np.exp(p-p.max());p/=p.sum();print('h',-sum(p*np.log(p)), 'mass head',sum(p[list(d)]),'space',p[sp].sum(),'cap',p[cap].sum(),'np prior',np.linalg.norm(u));print([(S[i],round(p[i],5)) for i in p.argsort()[-120:][::-1]]);print([ (S[i], round(np.log(p[i]),2)) for i in ws('time day August February John James England century band journey asteroid northern ancient sides would districts man people air release wrote homes film school public place army forces village the')])
```

</details>

<details>
<summary>22:37:25.828 · Return 030 · run_python · Completed</summary>

```text
Wall time: 7.7092 seconds
Output:
```

```text
h 7.308658416547669 mass head 0.39791934265784923 space 0.9720619519651056 cap 0.22195198039885322 np prior 9.941868869216682
[('Ġthe', np.float64(0.05082)), ('Ġ.', np.float64(0.03406)), ('Ġ,', np.float64(0.03406)), ('Ġof', np.float64(0.02523)), ('Ġand', np.float64(0.01869)), ('Ġin', np.float64(0.01869)), ('Ġa', np.float64(0.01385)), ('Ġto', np.float64(0.01385)), ('Ġwas', np.float64(0.0084)), ('ĠM', np.float64(0.00574)), ('Ġthat', np.float64(0.00509)), ('Ġfor', np.float64(0.00509)), ('Ġwith', np.float64(0.00509)), ('Ġby', np.float64(0.00509)), ('Ġas', np.float64(0.00509)), ('ĠThe', np.float64(0.00377)), ('Ġfrom', np.float64(0.00377)), ('Ġon', np.float64(0.00377)), ('Ġat', np.float64(0.00377)), ('Ġis', np.float64(0.00377)), ('ĠNew', np.float64(0.00344)), ('Ġ-', np.float64(0.00323)), ('ĠN', np.float64(0.00303)), ('ĠP', np.float64(0.00299)), ('Ġ1', np.float64(0.00286)), ('ĠR', np.float64(0.00283)), ('Ġ(', np.float64(0.0028)), ('Ġbe', np.float64(0.0028)), ('Ġwhich', np.float64(0.0028)), ('Ġ@', np.float64(0.0028)), ('Ġhis', np.float64(0.0028)), ('Ġhad', np.float64(0.0028)), ('Ġwere', np.float64(0.0028)), ('Ġhe', np.float64(0.0028)), ('Ġ)', np.float64(0.0028)), ('Ġare', np.float64(0.0028)), ('Ġit', np.float64(0.0028)), ('Ġan', np.float64(0.0028)), ('Ġ[', np.float64(0.00252)), ('ĠD', np.float64(0.00247)), ('Ġ2', np.float64(0.00245)), ('Ġ#', np.float64(0.00244)), ('ĠL', np.float64(0.00239)), ('Ġlast', np.float64(0.0023)), ('ĠS', np.float64(0.00226)), ('ĠB', np.float64(0.00219)), ('ĠF', np.float64(0.00209)), ('ĠT', np.float64(0.00202)), ('ĠU', np.float64(0.00197)), ('Ġhim', np.float64(0.00187)), ('Ġits', np.float64(0.00187)), ('Ġinto', np.float64(0.00187)), ('ĠIn', np.float64(0.00187)), ('Ġbut', np.float64(0.00187)), ('ĠHe', np.float64(0.00187)), ('ĠIt', np.float64(0.00187)), ('Ġtheir', np.float64(0.00187)), ('Ġwho', np.float64(0.00187)), ('Ġhas', np.float64(0.00187)), ('Ġ', np.float64(0.00187)), ('Ġone', np.float64(0.00187)), ('Ġ"', np.float64(0.00187)), ('Ġout', np.float64(0.00187)), ('Ġnot', np.float64(0.00187)), ('Ġor', np.float64(0.00187)), ('Ġalso', np.float64(0.00187)), ('Ġfirst', np.float64(0.00187)), ('Ġafter', np.float64(0.00187)), ('Ġwhen', np.float64(0.00187)), ('Ġthis', np.float64(0.00187)), ('ĊĊ', np.float64(0.00187)), ('Ġmore', np.float64(0.00187)), ('Ġduring', np.float64(0.00187)), ("Ġ'", np.float64(0.00187)), ('Ġthey', np.float64(0.00187)), ('Ġs', np.float64(0.00182)), ('Ġ&', np.float64(0.00176)), ('Ġsaid', np.float64(0.00165)), ('ĠW', np.float64(0.00165)), ('Ġsame', np.float64(0.00164)), ('Ġback', np.float64(0.00159)), ('ĠH', np.float64(0.00154)), ('ĠShe', np.float64(0.00154)), ('ĠV', np.float64(0.00153)), ('Ġr', np.float64(0.00146)), ('Ġm', np.float64(0.00146)), ('ĠG', np.float64(0.0014)), ('Ġt', np.float64(0.00138)), ('Ġv', np.float64(0.00137)), ('ĠBe', np.float64(0.00134)), ('Ċ', np.float64(0.00126)), ('Ġthese', np.float64(0.00126)), ('Ġnew', np.float64(0.00126)), ('Ġsome', np.float64(0.00126)), ('Ġher', np.float64(0.00126)), ('Ġshe', np.float64(0.00126)), ('Ġabout', np.float64(0.00126)), ('Ġtwo', np.float64(0.00126)), ('Ġmost', np.float64(0.00126)), ('-', np.float64(0.00126)), ('Ġall', np.float64(0.00126)), ('Ġyear', np.float64(0.00126)), ('Ġhave', np.float64(0.00126)), ('Ġover', np.float64(0.00126)), ('Ġonly', np.float64(0.00126)), ('Ġmade', np.float64(0.00126)), ('ĠA', np.float64(0.00126)), ('Ġyears', np.float64(0.00126)), ('Ġthan', np.float64(0.00126)), ('s', np.float64(0.00126)), ('Ġ=', np.float64(0.00126)), ('Ġbeen', np.float64(0.00126)), ('Ġother', np.float64(0.00126)), ('Ġthem', np.float64(0.00126)), ('Ġbetween', np.float64(0.00126)), ('@', np.float64(0.00126)), ('Ġwould', np.float64(0.00126)), ('ĠThis', np.float64(0.00126)), ('Ġtime', np.float64(0.00126)), ('Ġwill', np.float64(0.00124))]
[('Ġtime', np.float64(-6.68)), ('Ġday', np.float64(-7.62)), ('ĠAugust', np.float64(-8.22)), ('ĠFebruary', np.float64(-8.73)), ('ĠJohn', np.float64(-7.97)), ('ĠJames', np.float64(-8.84)), ('ĠEngland', np.float64(-9.79)), ('Ġcentury', np.float64(-12.02)), ('Ġband', np.float64(-8.7)), ('Ġjourney', np.float64(-10.73)), ('Ġasteroid', np.float64(-12.85)), ('Ġnorthern', np.float64(-10.17)), ('Ġancient', np.float64(-10.18)), ('Ġsides', np.float64(-9.14)), ('Ġwould', np.float64(-6.68)), ('Ġdistricts', np.float64(-12.51)), ('Ġman', np.float64(-7.48)), ('Ġpeople', np.float64(-7.7)), ('Ġair', np.float64(-7.96)), ('Ġrelease', np.float64(-9.22)), ('Ġwrote', np.float64(-9.19)), ('Ġhomes', np.float64(-10.96)), ('Ġfilm', np.float64(-8.56)), ('Ġschool', np.float64(-7.97)), ('Ġpublic', np.float64(-7.78)), ('Ġplace', np.float64(-8.35)), ('Ġarmy', np.float64(-10.73)), ('Ġforces', np.float64(-10.17)), ('Ġvillage', np.float64(-10.64)), ('Ġthe', np.float64(-2.98))]
```

</details>

**22:37:45.040** · Activity

- Rebalancing fragment priors
- Adjusting nonspace priors

**22:37:52.200** · Activity

- Tuning token priors
- Designing incomplete-name classifier

<details>
<summary>22:37:53.032 · Call 031 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import json,numpy as np
J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);kids={};ff=np.ones(len(S));rk=np.maximum(np.arange(len(S))-251,5)
for j,s in enumerate(J['merges'],256):l,r=s.split();kids.setdefault(l,set()).add(r);ff[V[l]]-=rk[V[l]]/rk[j];ff[V[r]]-=rk[V[r]]/rk[j]
for h in ['u','l','b']:
 w=[s for i,s in enumerate(S) if ff[i]<.1 and len(kids.get(s,()))>2 and ((s.startswith('Ġ') and (s[1:2].isupper() if h=='u' else s[1:2].islower())) if h!='b' else s[:1].islower())];print(h,len(w),w[:300:2])
```

</details>

<details>
<summary>22:37:54.992 · Return 031 · run_python · Completed</summary>

```text
Wall time: 1.9568 seconds
Output:
```

```text
u 569 ['ĠT', 'ĠI', 'ĠC', 'ĠB', 'ĠD', 'ĠW', 'ĠF', 'ĠG', 'ĠE', 'ĠJ', 'ĠK', 'ĠTh', 'ĠV', 'ĠCh', 'ĠRe', 'ĠWh', 'ĠAr', 'ĠAl', 'ĠLe', 'ĠAmeric', 'ĠPro', 'ĠBl', 'ĠZ', 'ĠAd', 'ĠSp', 'ĠBe', 'ĠX', 'ĠRep', 'ĠOr', 'ĠCon', 'ĠComm', 'ĠDr', 'ĠFl', 'ĠSy', 'ĠCan', 'ĠBr', 'ĠPr', 'ĠCo', 'ĠWar', 'ĠOb', 'ĠMin', 'ĠRes', 'ĠSec', 'ĠDem', 'ĠGr', 'ĠGu', 'ĠMc', 'ĠMed', 'ĠEn', 'ĠDep', 'ĠPart', 'ĠMe', 'ĠCal', 'ĠQu', 'ĠAb', 'ĠEm', 'ĠTH', 'ĠCont', 'ĠSm', 'ĠIntern', 'ĠAg', 'ĠDemocr', 'ĠBrit', 'ĠSpe', 'ĠPar', 'ĠEl', 'ĠMus', 'ĠGl', 'ĠCor', 'ĠBro', 'ĠMon', 'ĠDef', 'ĠCong', 'ĠDes', 'ĠGener', 'ĠSch', 'ĠComp', 'ĠServ', 'ĠDis', 'ĠPal', 'ĠIS', 'ĠPat', 'ĠBo', 'ĠIN', 'ĠReg', 'ĠSoc', 'ĠKore', 'ĠMod', 'ĠNet', 'ĠSl', 'ĠMor', 'ĠCons', 'ĠCoun', 'ĠLeg', 'ĠTrans', 'ĠSk', 'ĠBre', 'ĠPre', 'ĠPlay', 'ĠTur', 'ĠSand', 'ĠJe', 'ĠKe', 'ĠAngel', 'ĠBel', 'ĠMart', 'ĠRich', 'ĠUs', 'ĠFound', 'ĠDirect', 'ĠDel', 'ĠJer', 'ĠMo', 'ĠSol', 'ĠBer', 'ĠThom', 'ĠPort', 'ĠMex', 'ĠAlex', 'ĠMal', 'ĠMil', 'ĠCap', 'ĠRE', 'ĠMiss', 'ĠFore', 'ĠMad', 'ĠVer', 'ĠTre', 'ĠRel', 'ĠTra', 'ĠLou', 'ĠJud', 'ĠInf', 'ĠFre', 'ĠGuard', 'ĠRet', 'ĠProt', 'ĠSqu', 'ĠMcC', 'ĠStat', 'ĠAT', 'ĠAv', 'ĠPlan', 'ĠAtl', 'ĠGree', 'ĠLiber', 'ĠRad', 'ĠRev', 'ĠTechn', 'ĠFe']
l 1309 ['Ġt', 'Ġw', 'Ġc', 'Ġf', 'Ġan', 'Ġd', 'Ġth', 'Ġl', 'Ġe', 'Ġg', 'Ġu', 'Ġhe', 'Ġwe', 'Ġr', 'Ġpro', 'Ġde', 'Ġex', 'Ġsu', 'Ġal', 'Ġle', 'Ġpl', 'Ġgo', 'Ġj', 'Ġk', 'Ġtr', 'Ġne', 'Ġad', 'Ġcl', 'Ġim', 'Ġcomp', 'Ġag', 'Ġoff', 'Ġres', 'Ġper', 'Ġapp', 'Ġar', 'Ġqu', 'Ġpart', 'Ġbec', 'Ġrec', 'Ġro', 'Ġacc', 'Ġatt', 'Ġam', 'Ġcomm', 'Ġbet', 'Ġpo', 'Ġadd', 'Ġpol', 'Ġco', 'Ġpr', 'Ġsec', 'Ġinv', 'Ġbu', 'Ġrem', 'Ġrel', 'Ġsy', 'Ġreg', 'Ġimp', 'Ġbr', 'Ġdec', 'Ġbel', 'Ġprov', 'Ġob', 'Ġgu', 'Ġent', 'Ġac', 'Ġstud', 'Ġcol', 'Ġcount', 'Ġstr', 'Ġdiffere', 'Ġinter', 'Ġnum', 'Ġref', 'Ġconf', 'Ġspec', 'Ġear', 'Ġop', 'Ġgr', 'Ġsign', 'Ġser', 'Ġfollow', 'Ġmem', 'Ġext', 'Ġgovern', 'Ġcour', 'Ġread', 'Ġserv', 'Ġmed', 'Ġche', 'Ġrep', 'Ġfam', 'Ġchar', 'Ġcor', 'Ġinf', 'Ġwar', 'Ġhead', 'Ġstat', 'Ġiss', 'Ġexpl', 'Ġdevelop', 'Ġpass', 'Ġresp', 'Ġcomple', 'Ġfil', 'Ġdist', 'Ġprot', 'Ġcontro', 'Ġallow', 'Ġincre', 'Ġty', 'Ġopp', 'Ġdirect', 'Ġseem', 'Ġtra', 'Ġform', 'Ġsoc', 'Ġhum', 'Ġmark', 'Ġbus', 'Ġimport', 'Ġtest', 'Ġrest', 'Ġpartic', 'Ġdem', 'Ġbro', 'Ġeas', 'Ġide', 'Ġpolit', 'Ġcamp', 'Ġpos', 'Ġcap', 'Ġpat', 'Ġmil', 'Ġchang', 'Ġvis', 'Ġconst', 'Ġoper', 'Ġann', 'Ġsol', 'Ġdr', 'Ġest', 'Ġtechn', 'Ġrese', 'Ġexpect', 'Ġdev', 'Ġorgan', 'Ġperform', 'Ġair']
b 559 ['a', 'd', 'h', 'l', 'o', 's', 'u', 'in', 'on', 'at', 'it', 'an', 'es', 'ing', 'al', 'ic', 'le', 'om', 'ent', 've', 'ly', 'id', 'ut', 'im', 'ow', 'ad', 'ig', 'ver', 'ld', 'ith', 'ce', 'ol', 'ch', 'ill', 'ag', 'ke', 'her', 'ul', 'ri', 'ore', 'um', 'and', 'est', 'ab', 'th', 'op', 'res', 'ant', 'os', 'oc', 'nt', 'pe', 'art', 'ust', 'all', 'red', 'âĢ', 'ear', 'our', 'gh', 'ast', 'ud', 'rou', 'ok', 'ff', 'pl', 'ure', 'ine', 'ong', 'ue', 'ind', 'ber', 'act', 'cc', 'ip', 'ub', 'ace', 'ary', 'ry', 'ook', 'so', 'ib', 'ile', 'ord', 'own', 'ress', 'av', 'ru', 'ick', 'reat', 'port', 'du', 'ang', 'te', 'ors', 'ink', 'ish', 'ild', 'oll', 'ell', 'ft', 'aw', 'ne', 'ict', 'ec', 'oy', 'ater', 'iff', 'ident', 'ph', 'fore', 'tern', 'ath', 'oss', 'rit', 'man', 'row', 'rib', 'hen', 'oth', 'ram', 'ps', 'ef', 'ax', 'omet', 'ren', 'olog', 'ump', 'cy', 'hes', 'ier', 'ank', 'ract', 'ci', 'ek', 'arch', 'ner', 'oot', 'ets', 'land', 'pr', 'co', 'att', 'cent', 'con', 'ik', 'ox', 'med', 'ple', 'ric']
```

</details>

**22:38:08.877** · Activity

- Designing Zipf prior scores
- Checking round11 score

<details>
<summary>22:38:08.952 · Call 032 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-11"
}
```

</details>

<details>
<summary>22:44:32.984 · Return 032 · run_python · Completed</summary>

```text
Wall time: 384.0255 seconds
Output:
```

```text
{"request_id":"wiki-body-11","round":11,"remaining":39,"training_unlocked_round":1,"status":"completed","ppl":815.9389944259491}
```

</details>

**22:44:56.915** · Activity

- Optimizing context-based trigrams
- Refining conditional output classes

**22:45:13.044** · Activity

- Constructing uppercase direction
- Constructing conditional bias
- Implementing null fallback

**22:45:27.469** · Activity

- Adding sentinel cancellation
- Designing zeroed sentinel states
- Designing sentinel cleanup

**22:45:39.764** · Activity

- Tuning marker gate parameters
- Computing distance-match keys

**22:45:54.514** · Activity

- Computing trigram key norm
- Allocating MLP1 gating units

**22:46:09.648** · Activity

- Adding trigram null gating
- Refining r12 null gating

### 22:46:09.721 · Progress

Round 11 is the new best at 815.94 training PPL; the fixed prior alone scored 3,090. The useful changes were exact detectors for common words and a cache key that includes the preceding neighborhood. I’ll refine that version, especially its treatment of word fragments and weak cache matches.

<details>
<summary>22:47:24.943 · Call 033 · submit_weights · Round 12</summary>

```json
{
  "request_id": "wiki-body-12",
  "reason": "Improve the prior on BPE fragments and initials, extend English collocations, and use norm-corrected predecessor matching. A common punctuation marker supplies a near-zero fallback value for weak matches."
}
```

`source`

```python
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
```

</details>

<details>
<summary>22:47:56.048 · Return 033 · submit_weights · Completed</summary>

```text
Wall time: 31.1291 seconds
Output:
```

```text
{"request_id":"wiki-body-12","round":12,"remaining":38,"training_unlocked_round":1,"status":"running"}
```

</details>

**22:48:04.411** · Activity

- Waiting for score

<details>
<summary>22:48:04.479 · Call 034 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-12"
}
```

</details>

<details>
<summary>22:55:45.743 · Return 034 · run_python · Completed</summary>

```text
Wall time: 461.2629 seconds
Output:
```

```text
{"request_id":"wiki-body-12","round":12,"remaining":38,"training_unlocked_round":1,"status":"completed","ppl":818.4974618475213}
```

</details>

**22:56:03.034** · Activity

- Testing Fourier-based trigram retrieval
- Preparing clock-basis query

**22:56:03.037** · Follow-up to [induction](Collaborators/induction.md)

**22:56:10.491** · Follow-up to [rules](Collaborators/rules.md)

**22:56:34.428** · Activity

- Designing MLP1 context smoothing
- Wiring MLP1 context slots
- Adding semantic readout conditioning

**22:56:34.438** · Message from [rules](Collaborators/rules.md)

**22:56:59.882** · Activity

- Projecting residual semantic content
- Designing low-rank semantic projector
- Writing semantic activations

**22:56:59.887** · Message from [induction](Collaborators/induction.md)

**22:57:25.272** · Activity

- Deriving topic clusters
- Building topic prototypes
- Checking R4 topic extraction

**22:57:36.116** · Activity

- Designing saturating topic mapping
- Refining class-topic boosts
- Storing recency features

**22:57:36.122** · Message from [induction](Collaborators/induction.md)

**22:57:46.480** · Activity

- Analyzing frozen embeddings

**22:57:46.486** · Message from [rules](Collaborators/rules.md)

**22:57:54.110** · Message to [rules](Collaborators/rules.md)

**22:59:30.949** · Context compacted

<details>
<summary>22:59:36.223 · Collaborator status</summary>

- main · running
- [induction](Collaborators/induction.md) · running
- [prior](Collaborators/prior.md) · completed
- [rules](Collaborators/rules.md) · running

</details>

**22:59:36.228** · Message from [rules](Collaborators/rules.md)

**22:59:36.229** · Message from [induction](Collaborators/induction.md)

**22:59:36.231** · Message from [rules](Collaborators/rules.md)

**22:59:36.232** · Message from [induction](Collaborators/induction.md)

**22:59:46.688** · Activity

- Inspecting messages first

**22:59:46.728** · Message to [rules](Collaborators/rules.md)

<details>
<summary>22:59:52.672 · Call 035 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np,json
E=np.load('/data/wte.npy');P=np.load('/data/wpe.npy'); m=E.mean(0);print(np.linalg.norm(m),np.std(E),np.std(P));print(np.linalg.eigvalsh(np.cov(E.T))[::32]);print(json.load(open('/work/tokenizer.json'))['model'].keys())
```

</details>

<details>
<summary>22:59:57.801 · Return 035 · run_python · Completed</summary>

```text
Wall time: 5.1245 seconds
Output:
```

```text
2.052131 0.1436955 0.122691244
[1.65200833e-07 2.66260566e-03 4.54490622e-03 5.90672368e-03
 6.87435793e-03 7.61871958e-03 8.24575373e-03 8.79400772e-03
 9.32715897e-03 9.84545180e-03 1.03776953e-02 1.09099837e-02
 1.15396084e-02 1.21740825e-02 1.29208336e-02 1.38654609e-02
 1.49508539e-02 1.64625609e-02 1.83618370e-02 2.08357493e-02
 2.37105716e-02 2.68117421e-02 3.07438250e-02 3.86415920e-02]
dict_keys(['dropout', 'unk_token', 'continuing_subword_prefix', 'end_of_word_suffix', 'fuse_unk', 'vocab', 'merges'])
```

</details>

**22:59:57.804** · Message from [rules](Collaborators/rules.md)

**23:00:05.558** · Activity

- Writing reusable builder

**23:00:05.566** · Message from [induction](Collaborators/induction.md)

**23:00:15.731** · Activity

- Inspecting WPE similarity

**23:00:15.737** · Message from [rules](Collaborators/rules.md)

**23:00:26.938** · Activity

- Designing stronger prior

### 23:00:26.988 · Progress

I’ll try adding topic context without changing the unigram prior: hand-written groups of related words will act as cues, and attention will pool them over the recent passage. The question is whether that helps predict related words that haven’t appeared yet, beyond what the copy heads already do.

<details>
<summary>23:02:08.270 · Call 036 · submit_weights · Round 13</summary>

```json
{
  "request_id": "wiki-body-13",
  "reason": "Combine analytic syntax and induction with a persistent bank of manually specified encyclopedic topic cues; pool nonnegative semantic evidence and emit bounded topic logit shifts."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');V=json.load(open('/work/tokenizer.json'))['model'];mer=V['merges'];V=V['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(182)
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
cs={};decl='th:the|ar:a an|dt:this that these those each any another some all no both many most several every such other|of:of|to:to|pp:in at from on by with for into over after before during through under between against without around near within since|as:as like than until while although if when because|cj:and or but|be:was is were are am been being|bi:be|hv:has have had|md:will would may might must should can could did does do|rl:which who whom whose where|pr:he she they it we you I there|po:his its their her my your our whose|pe:him them us me himself themselves|av:also later first then still already previously often|nt:not never|st:The A An His Its Their This These It He She In During After Following However At As On By From Although|co:,|cl:. ! ?|op:(|cp:)|qt:"|ap:\'|eq:=|at:@|cn:: ;|and:and'
for row in decl.split('|'):
 k,t=row.split(':',1);cs[k]=ws(t)
cs.update(sp=ids('_'),nl=ids('ĊĊ'),lf=ids('Ċ'),da=ids('- /'),at2=ids('@'),ss=ids('s'),sy=ids('%'))
def filt(f):return [j for j,s in enumerate(S) if f(s)]
cs.update(n=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s[1:].isalpha() and s+'s' in V and s+'ing' not in V and s+'ed' not in V),pl=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s.endswith('s') and s[:-1] in V and len(s)>4),v=filt(lambda s:s.startswith('Ġ') and s+'ing' in V and s+'ed' in V),ed=filt(lambda s:s.startswith('Ġ') and s.endswith('ed') and s[1:].isalpha()),ing=filt(lambda s:s.startswith('Ġ') and s.endswith('ing') and s[1:].isalpha()),j=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and (s+'ly' in V or s.endswith(('ous','ful','ical','ive','less','able')))),ly=filt(lambda s:s.startswith('Ġ') and s.endswith('ly')),nm=filt(lambda s:s.startswith('Ġ') and len(s)>3 and s[1:].istitle() and s[1:].isalpha()),nu=filt(lambda s:s.startswith('Ġ') and s[1:].isdigit()),fr=filt(lambda s:not s.startswith('Ġ') and s.isalpha() and s.islower()),dg=filt(lambda s:s.isdigit()))
left=set(t.split(' ')[0] for t in mer if isinstance(t,str));cs['px']=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and len(s)>2 and len(s)<6 and s in left and s+'s' not in V and s+'ed' not in V and s+'ing' not in V)
cs={k:v for k,v in cs.items() if len(v)};keys=list(cs);M=np.array([Y[v].mean(0) for v in cs.values()]);w=len(M);T=np.zeros((w,w))
rules='''th ar dt po:th ar dt po of to pp cj be hv md rl pr pe co cl sp -4.5/n pl j 1.7/nm nu ing .8
of:th ar 2.4/nm n po ing 1.2/of to cj be bi md co cl -4
pp:th ar dt po 2.0/nm nu 1.5/pp of to be md co cl -3
to:v bi hv 2.8/th ar 1.2/ed ing of pp cj co cl be -2.5
as:th ar pr 1.1/co cl -2
cj and:th ar po dt nm pr 1/cj of co cl -3
be:ed ing j 2.1/ar nt av 1.5/be bi hv md of cl -3
bi:ed ing j 2.6/ar av .8/be bi hv md -3
hv:ed 2.6/nt av .9/be of hv -2
md:v bi hv 2.6/nt 1.8/pr md ed of cl -3.5
pr:be hv md 2.5/ed v av 1.4/pr pe of th ar -2
rl:be hv md pr 1.6/ed v 1/rl of co cl -3
pe:cl co pp 1.3/th ar pr -1.5
n pl nm:of co cl be pp 1.1/th ar dt po -1.6
nm:nm 1.5/fr .8
j:n pl 2.1/j .6/be cj of cl -1.4
ed:pp th ar po to 1.2/ed md -2
v:th ar pp po to .9/md be -1.5
ly:ed j v .9
nu:n pl at 1.8/dg .8/be pr -1.4
co:th pr cj and nm po rl 1.1/co cl -5
cl:st 4.8/nm 1.8/sp 3.5/th ar dt of to pp po cj be bi md co cl -4
st:n nm j 1/th ar of co cl -2
op:nm nu 2.2/cp cl -3
cp:cl co 2.8
qt:nm st 1
sp:nl 15/lf 11/n pl fr -2
nl:eq 6/st 4/lf nl 9/nm 1
lf:lf nl 8/eq 6/st 4
at:da 13
at2:fr 1.5/n j nm 1
da:at2 12
ap:ss 11
ss:n j pl 1.7
eq:eq 6/sp 5/nm 3
px:fr 2.8
fr:fr 1.3/cl co .6
dg:dg 1.6/at 1.5'''
for row in rules.splitlines():
 ks,ts=row.split(':');
 for g in ts.split('/'):
  v=g.split();
  for k in ks.split():
   for o in v[:-1]:
    if k in cs and o in cs:T[keys.index(k),keys.index(o)]+=float(v[-1])
broad='n pl v ed ing j ly nm nu fr dg px'.split();lex={}
for k in keys:
 if k not in broad:
  for j in cs[k]:
   lex[j]=k;s0=S[j];v='Ġ'+s0[1:].capitalize();
   if s0.startswith('Ġ') and len(s0)>1 and v in V:lex[V[v]]=k
Ma=np.vstack([Y[list(lex)],M[[keys.index(k) for k in broad]]]);Ta=T[[keys.index(k) for k in list(lex.values())+broad]]
def dual(ix,c,G,reg=.10):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=G[:,ix]@A;z=g@G[:,ix].T;g=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);g/=np.sum(g*G[:,ix],1)[:,None];o=np.zeros_like(G);o[:,ix]=g;return o
sd=53.5;gain=.035;ix0=np.arange(10,768);D=dual(ix0,C+p,Ma);O=dual(ix0,C,M);gs=112;s=gs+w;N=len(D);mi=B(0,'mlp_in.weight');mb=B(0,'mlp_in.bias');mo=B(0,'mlp_out.weight');mi[:N]=mi[N:2*N]=8*sd*D;mb[:N]=-3.15;mb[N:2*N]=-6.95;mo[gs:s,:N]=3/3.8*Ta.T;mo[gs:s,N:2*N]=-mo[gs:s,:N]
# Nonnegative pre-pooling topic features, then compressed rolling context at block 1.
topics='''album single records charts song music recording label released track band Billboard
guitar guitarist vocalist drums bass rock drummer singer tour punk
orchestra composer symphony opera piano concert conductor violin performed composed
film cinema director movie screenplay actress actor production studio cast scenes
episode television season series aired viewers broadcast network show episodes
game player Nintendo PlayStation games gameplay console level multiplayer graphics developers
author novel book novelist publication wrote publisher chapters story literary characters
painting artist exhibition museum portrait sculpture gallery art works painter
league goals club football team striker midfielder match Cup soccer scored
quarterback yards touchdown offense NFL football game bowl punt field
baseball innings batting pitcher Yankees runs roster Dodgers inning hits
cricket wicket wickets bowling batsman innings bowler Test overs runs
Olympic tournament medal event athlete championship final world gold silver won
race driver circuit lap cars Prix Grand car pole qualifying team
army battle regiment troops soldiers cavalry infantry attack forces campaign command
ship cruiser navy fleet vessel naval guns destroyer ships Navy crew
aircraft fighter flight engine aviation pilot squadron bomber flying air
county city municipal district town village settlement area population community located
valley mountain peak hills river lake south north miles elevation range
railway station route road highway junction traffic line train terminus opened
building architecture construction architect church cathedral tower facade floor roof built stone
king queen prince royal throne reign emperor son marriage dynasty crown duke
party elections election minister government political seats parliament votes elected office
court case defendant trial law Supreme ruled legal appeal charges judge
education school college university professor degree students scholar studied research
church bishop pope saint parish religion priest monastery abbey Christian religious
species genus birds habitat breeding male female eggs plumage feathers population
plants flowers tree species botanical genus leaves native fruit grows garden
patients medical treatment symptoms hospital disease clinical health therapy infection
power energy theory physical quantum mass particles electron field equations
orbit planet solar Earth launch mission star spacecraft stellar telescope space
software system processor computer data computing code program users version
company business corporation sales shares firm acquisition industry market financial
archaeological century ancient ruins temple excavations tomb site excavated evidence
hurricane storm tropical winds damage rainfall cyclone flooding landfall season
engine vehicle cars design production speed motor wheels chassis transmission
language languages word dialect linguistic alphabet words written speech grammar'''
G=np.array([Y[ws(t)].mean(0) for t in topics.splitlines()]);nt=len(G);G-=G.mean(0);A0=np.linalg.inv((C+.012*I)[10:,10:]);H=M[:,10:];za=H@A0;R0=A0-za.T@np.linalg.solve(za@H.T+np.diag(np.diag(za@H.T))*.13,za);g=G[:,10:]@R0;a=g@G[:,10:].T;g=np.linalg.solve(a+.55*np.diag(np.diag(a)),g);g/=np.sum(g*G[:,10:],1)[:,None];Z=np.zeros_like(G);Z[:,10:]=g
st=s+nt;en=st+nt;mi[2*N:2*N+nt]=sd*6*Z;mb[2*N:2*N+nt]=-1.3;mo[s:st,2*N:2*N+nt]=4*np.eye(nt)
# clock and anchor
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-52];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx
q=B(1,'qkv.weight');out=B(1,'attn_out.weight');
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64)
k=192;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for l,n,amp in [(4,.045,.72),(5,.35,.28)]:
 k=64*l;clk(q,k,n);q[1536+k:1536+k+nt,s:st]=sd*np.eye(nt);out[st:en,k:k+nt]=amp*np.eye(nt)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<4:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 else:clk(q,k,.056)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,11,.012,False),(512,256,c2,.48,.007,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,idx]=sd*F.T
 if top:qb[sl]=-mu[idx]@F
 out[np.ix_(idx,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=O.T*.98/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w]
# saturation of topic bump at 3.1; inactive if averaged evidence <.75
r=2*w;mi[r:r+nt,st:en]=mi[r+nt:r+2*nt,st:en]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.0;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain
b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>23:02:38.458 · Return 036 · submit_weights · Completed</summary>

```text
Wall time: 30.1793 seconds
Output:
```

```text
{"request_id":"wiki-body-13","round":13,"remaining":37,"training_unlocked_round":1,"status":"running"}
```

</details>

**23:02:38.461** · Message from [rules](Collaborators/rules.md)

**23:02:38.462** · Message from [induction](Collaborators/induction.md)

**23:02:38.463** · Message from [rules](Collaborators/rules.md)

**23:02:38.465** · Message from [induction](Collaborators/induction.md)

**23:02:38.466** · Message from [induction](Collaborators/induction.md)

**23:02:50.573** · Activity

- Inspecting WPE asset geometry

<details>
<summary>23:02:50.772 · Call 037 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import numpy as np
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');m=E.mean(0);C=np.cov(E.T);P-=P.mean(0);a,U=np.linalg.eigh(C);R=(U/np.sqrt(a+.0005));Z=P@R;D,V=np.linalg.eigh(Z.T@Z/1024);print(D[-48:][::-1]);A=Z@V[:,::-1];print('first-last vectors squared variation, lag deviations at 1,4,32 tokens');
for j in [0,1,2,3,4,5,6,7,8,12,16,24,32,48,64,100,150,200]:
 b=A[:,j];print(j,np.round([np.std(b[:20]),np.std(b[512:]),*[np.linalg.norm(b[512+n:]-b[512:-n])/np.sqrt(512-n) for n in [1,4,32]]],3))
```

</details>

<details>
<summary>23:03:04.715 · Return 037 · run_python · Completed</summary>

```text
Wall time: 13.9395 seconds
Output:
```

```text
[3.76255276e+03 3.42048401e+03 9.90680244e+02 1.29355531e+02
 9.04478761e+01 6.47572711e+01 4.49820321e+01 2.09620128e+01
 1.48687910e+01 1.02260080e+01 8.41325484e+00 8.13215927e+00
 3.78604299e+00 3.15501513e+00 2.12864995e+00 1.36868551e+00
 1.28893912e+00 9.96385953e-01 7.08226735e-01 6.47676789e-01
 4.26072247e-01 3.83012499e-01 2.99478983e-01 2.44391203e-01
 1.53935483e-01 1.44048566e-01 1.20698479e-01 9.51563364e-02
 8.42053044e-02 7.16964806e-02 6.67793437e-02 5.72623301e-02
 5.68522247e-02 5.01585732e-02 4.79282538e-02 4.66413741e-02
 3.92055332e-02 3.65765970e-02 3.13545323e-02 2.95331785e-02
 2.77535075e-02 2.43215012e-02 2.39202873e-02 2.15353864e-02
 2.04686645e-02 1.96077922e-02 1.86328088e-02 1.77897396e-02]
first-last vectors squared variation, lag deviations at 1,4,32 tokens
0 [15.475 63.168  1.742  3.651 25.621]
1 [ 5.416 60.457  1.404  3.351 24.131]
2 [ 2.394 16.253  2.762  2.831  5.024]
3 [ 2.894 10.624  1.358  1.406  4.02 ]
4 [6.277 5.638 0.201 0.549 3.758]
5 [5.309 6.939 0.302 0.995 7.106]
6 [9.778 4.518 0.698 0.822 3.029]
7 [17.247  3.908  0.317  0.602  3.832]
8 [19.444  2.907  0.184  0.403  2.796]
12 [5.616 1.38  0.271 0.407 1.663]
16 [4.604 0.995 0.209 0.284 1.25 ]
24 [0.464 0.364 0.159 0.202 0.56 ]
32 [0.531 0.246 0.252 0.264 0.372]
48 [0.211 0.125 0.191 0.168 0.177]
64 [0.106 0.107 0.155 0.147 0.15 ]
100 [0.049 0.068 0.099 0.095 0.095]
150 [0.038 0.05  0.072 0.069 0.071]
200 [0.022 0.04  0.056 0.057 0.056]
```

</details>

**23:03:27.282** · Activity

- Inspecting cs st override rules
- Measuring asset-based classification
- Building phrase templates

**23:03:35.345** · Activity

- Planning forecast feature routing
- Refining MLP1 heuristics

<details>
<summary>23:03:35.403 · Call 038 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-13"
}
```

</details>

<details>
<summary>23:10:25.268 · Return 038 · run_python · Completed</summary>

```text
Wall time: 409.8607 seconds
Output:
```

```text
{"request_id":"wiki-body-13","round":13,"remaining":37,"training_unlocked_round":1,"status":"completed","ppl":758.2104637566575}
```

</details>

**23:10:25.270** · Received [rules · reply 3](Collaborators/rules.md#reply-3)

**23:10:25.271** · Message from [induction](Collaborators/induction.md)

**23:10:25.272** · Received [induction · reply 3](Collaborators/induction.md#reply-3)

**23:10:45.943** · Activity

- Implementing compact repetition
- Building lexical bias rows
- Designing lexical rule DSL

**23:11:00.744** · Activity

- Designing bigram branch
- Designing shared output basis
- Encoding combined rule emissions

**23:11:21.647** · Activity

- Preparing target ID sets
- Building SVD output basis
- Simplifying builder functions

<details>
<summary>23:13:23.458 · Call 039 · submit_weights · Round 14</summary>

```json
{
  "request_id": "wiki-body-14",
  "reason": "Add a handwritten collocation and agreement branch to round 13, decomposing its lexeme-specific output shifts and the syntax shifts into the same 92 carrier coordinates."
}
```

`source`

```python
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
cs={};decl='th:the|ar:a an|dt:this that these those each any another some all no both many most several every such other|of:of|to:to|pp:in at from on by with for into over after before during through under between against without around near within since|as:as like than until while although if when because|cj:and or but|be:was is were are am been being|bi:be|hv:has have had|md:will would may might must should can could did does do|rl:which who whom whose where|pr:he she they it we you I there|po:his its their her my your our whose|pe:him them us me himself themselves|av:also later first then still already previously often|nt:not never|st:The A An His Its Their This These It He She In During After Following However At As On By From Although|co:,|cl:. ! ?|op:(|cp:)|qt:"|ap:\'|eq:=|at:@|cn:: ;|and:and'
for row in decl.split('|'):
 k,t=row.split(':',1);cs[k]=ws(t)
cs.update(sp=ids('_'),nl=ids('ĊĊ'),lf=ids('Ċ'),da=ids('- /'),at2=ids('@'),ss=ids('s'),sy=ids('%'))
def filt(f):return [j for j,s in enumerate(S) if f(s)]
cs.update(n=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s[1:].isalpha() and s+'s' in V and s+'ing' not in V and s+'ed' not in V),pl=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s.endswith('s') and s[:-1] in V and len(s)>4),v=filt(lambda s:s.startswith('Ġ') and s+'ing' in V and s+'ed' in V),ed=filt(lambda s:s.startswith('Ġ') and s.endswith('ed') and s[1:].isalpha()),ing=filt(lambda s:s.startswith('Ġ') and s.endswith('ing') and s[1:].isalpha()),j=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and (s+'ly' in V or s.endswith(('ous','ful','ical','ive','less','able')))),ly=filt(lambda s:s.startswith('Ġ') and s.endswith('ly')),nm=filt(lambda s:s.startswith('Ġ') and len(s)>3 and s[1:].istitle() and s[1:].isalpha()),nu=filt(lambda s:s.startswith('Ġ') and s[1:].isdigit()),fr=filt(lambda s:not s.startswith('Ġ') and s.isalpha() and s.islower()),dg=filt(lambda s:s.isdigit()))
left=set(t.split(' ')[0] for t in J['merges'] if isinstance(t,str));cs['px']=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and 2<len(s)<6 and s in left and s+'s' not in V and s+'ed' not in V and s+'ing' not in V);cs={k:v for k,v in cs.items() if len(v)};keys=list(cs);M=np.array([Y[v].mean(0) for v in cs.values()]);w=len(M);T=np.zeros((w,w))
rules='''th ar dt po:th ar dt po of to pp cj be hv md rl pr pe co cl sp -4.5/n pl j 1.7/nm nu ing .8
of:th ar 2.4/nm n po ing 1.2/of to cj be bi md co cl -4
pp:th ar dt po 2.0/nm nu 1.5/pp of to be md co cl -3
to:v bi hv 2.8/th ar 1.2/ed ing of pp cj co cl be -2.5
as:th ar pr 1.1/co cl -2
cj and:th ar po dt nm pr 1/cj of co cl -3
be:ed ing j 2.1/ar nt av 1.5/be bi hv md of cl -3
bi:ed ing j 2.6/ar av .8/be bi hv md -3
hv:ed 2.6/nt av .9/be of hv -2
md:v bi hv 2.6/nt 1.8/pr md ed of cl -3.5
pr:be hv md 2.5/ed v av 1.4/pr pe of th ar -2
rl:be hv md pr 1.6/ed v 1/rl of co cl -3
pe:cl co pp 1.3/th ar pr -1.5
n pl nm:of co cl be pp 1.1/th ar dt po -1.6
nm:nm 1.5/fr .8
j:n pl 2.1/j .6/be cj of cl -1.4
ed:pp th ar po to 1.2/ed md -2
v:th ar pp po to .9/md be -1.5
ly:ed j v .9
nu:n pl at 1.8/dg .8/be pr -1.4
co:th pr cj and nm po rl 1.1/co cl -5
cl:st 4.8/nm 1.8/sp 3.5/th ar dt of to pp po cj be bi md co cl -4
st:n nm j 1/th ar of co cl -2
op:nm nu 2.2/cp cl -3
cp:cl co 2.8
qt:nm st 1
sp:nl 15/lf 11/n pl fr -2
nl:eq 6/st 4/lf nl 9/nm 1
lf:lf nl 8/eq 6/st 4
at:da 13
at2:fr 1.5/n j nm 1
da:at2 12
ap:ss 11
ss:n j pl 1.7
eq:eq 6/sp 5/nm 3
px:fr 2.8
fr:fr 1.3/cl co .6
dg:dg 1.6/at 1.5'''
for row in rules.splitlines():
 ks,ts=row.split(':')
 for g in ts.split('/'):
  v=g.split()
  for k in ks.split():
   for o in v[:-1]:
    if k in cs and o in cs:T[keys.index(k),keys.index(o)]+=float(v[-1])
broad='n pl v ed ing j ly nm nu fr dg px'.split();lex={}
for k in keys:
 if k not in broad and k!='st':
  for j in cs[k]:
   lex[j]=k;s0=S[j];v='Ġ'+s0[1:].capitalize()
   if s0.startswith('Ġ') and len(s0)>1 and v in V:lex[V[v]]=k
Ma=np.vstack([Y[list(lex)],M[[keys.index(k) for k in broad]]]);Ta=T[[keys.index(k) for k in list(lex.values())+broad]]
def dual(ix,c,G,reg=.10):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=G[:,ix]@A;z=g@G[:,ix].T;g=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);g/=np.sum(g*G[:,ix],1)[:,None];o=np.zeros_like(G);o[:,ix]=g;return o
ix0=np.arange(10,768);D=dual(ix0,C+p,Ma);O=dual(ix0,C,M);N=len(D)
# Explicit local lexical preferences and collocations. Slash separates strengths.
pairs='''in of on during throughout within into around among:the 1.1/a -.8
of:its his their her .7/them which whom 1.8
at:least once times 3.3/night home first 2
as:a an 1.9/well 5.3/part 3.1/many much early if 2.5/their its his .6
an:American English early important additional independent 2.3/first new -.9
the:first same 2.0/United second time following last most other only original two new city end 1.4
a:number result series member total group variety 2/large few single new small further 1.3
and:then later subsequently eventually also 1.5/in was his the .5
or:more less other 2.2
but:also instead later 2.3/was did had not 1.2
with:a an his their 1.0/whom 2.1
from:which 2.0/its his their 1
by:the .7/then 1.8
for:example instance 4.2/his her its their 1.1
on:behalf board 3
under:construction pressure 2
throughout:during -2/its his the 1
following:year day morning month season 3.5/the 1.0
including:a 1.1/several 2.3
to:be 1.1/have .8/its his the .6
more less:than 5.2/likely 2.3
rather:than 6
such:as 6.4/a 1.5
well:as 4.6/known 4.1
one:of 4.1/another 3.5
number series group variety majority rest member members part portion form period lack result course end beginning middle center centre top side half total pair kind amount type:of 4.1
due owing according prior:to 6.1
known:as 4.8/for 2.8
based:on 5.4/in 2.6
because:of 4.8
along:together 1.5/with 5.1
compared:with to 4.1
consisted:of 6
located:in 5/near 3
born:in 4.2/on 3.4
married:to 3.3
named:after 3.8
led:to by 3.6
used:to 3.4/as for 2.3
went:on to 3.6
took:place 5.3/over part 3.4
taking:place part 3.8
set:up 3.8/out 2.1
out:of 5.2/to 1.4
up:to 3.6/with 1.8
despite:this the 1.3
became:a an the 3.2/known 2.8
became remained later:one 1.8
began continued wanted able tried designed allowed forced decided:to 5.0
had:been 4.6/a 1/not 2.1
has have:having -2/been 4.5/not 1.9
would should may might could can:be 2.5/have 2.4/not 2.0
was is:born named originally 2.3/first later also 1.3/a an 1.3/not 1.0
were are:both also 1.3/made used found 1.8
did:so 3.2/not 3.5
he she it:was 1.9/is has had 1.1/were are have -3
they we:were are have 2.5/was is has -3.4
who:had was 1.5
there:were was are is 3.1
both:either -2/the 1.2
each:other 4.6/of 2.6
most:of 2.5/important 2.3
many some several all none two three four:of 2.3
other:hand 3.4
not:only 4.0/be been have 1.2
so:that 4.2
sought:to 5
, :and but which who while with where including 1.4/however 2.6
.:The 1.4/He It In This A However She They His After As During 1.3
(:born 3.9
World:War 6.9/Cup 5.0/Series Championship 4.4
New:York 8.4/Zealand 7.8/Jersey England Orleans 6.4
United:States Kingdom 8.5/Nations 6.5
British:Empire Army 4.0
North South:America Africa Korea Carolina 6.0/American African 4.7
Los:Angeles 9
San:Francisco Diego 8.6
Sri:Lanka 9
Prime:Minister 7.5
National:Park League Football Association 4.7
University:of 4.8
Kingdom:of 3.6
Civil:War 7.6
Air:Force 6.8
Royal:Navy Air 6.3
Supreme:Court 8.7
High:School 7.7
Academy:Awards Award 7.3
United States:Army Navy 2.4
January February March April May June July August September October November December:1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 1.9
percent:of 3.6''';pd={};outs={}
for row in pairs.splitlines():
 ss,rr=row.split(':');sr=ws(ss);sr+=ws(' '.join(t.capitalize() for t in ss.split() if t.islower()))
 for g0 in rr.split('/'):
  a=g0.split();ys=ws(' '.join(a[:-1]));outs.update(dict.fromkeys(ys))
  for j in sr:pd.setdefault(j,{}).update(dict.fromkeys(ys,float(a[-1])))
outs=list(outs);pm=np.array([[r.get(o,0) for o in outs] for r in pd.values()]);O2=dual(ix0,C,Y[outs],.12);GG=np.vstack([Ta@O*.98,pm@O2]);Gd=np.linalg.svd(GG,full_matrices=False)[2][:92];coef=GG@Gd.T;gs=112;s=gs+len(Gd)
mi=B(0,'mlp_in.weight');mb=B(0,'mlp_in.bias');mo=B(0,'mlp_out.weight');mi[:N]=mi[N:2*N]=8*sd*D;mb[:N]=-3.15;mb[N:2*N]=-6.95;mo[gs:s,:N]=3/3.8*coef[:N].T;mo[gs:s,N:2*N]=-mo[gs:s,:N]
topics='''album single records charts song music recording label released track band Billboard
guitar guitarist vocalist drums bass rock drummer singer tour punk
orchestra composer symphony opera piano concert conductor violin performed composed
film cinema director movie screenplay actress actor production studio cast scenes
episode television season series aired viewers broadcast network show episodes
game player Nintendo PlayStation games gameplay console level multiplayer graphics developers
author novel book novelist publication wrote publisher chapters story literary characters
painting artist exhibition museum portrait sculpture gallery art works painter
league goals club football team striker midfielder match Cup soccer scored
quarterback yards touchdown offense NFL football game bowl punt field
baseball innings batting pitcher Yankees runs roster Dodgers inning hits
cricket wicket wickets bowling batsman innings bowler Test overs runs
Olympic tournament medal event athlete championship final world gold silver won
race driver circuit lap cars Prix Grand car pole qualifying team
army battle regiment troops soldiers cavalry infantry attack forces campaign command
ship cruiser navy fleet vessel naval guns destroyer ships Navy crew
aircraft fighter flight engine aviation pilot squadron bomber flying air
county city municipal district town village settlement area population community located
valley mountain peak hills river lake south north miles elevation range
railway station route road highway junction traffic line train terminus opened
building architecture construction architect church cathedral tower facade floor roof built stone
king queen prince royal throne reign emperor son marriage dynasty crown duke
party elections election minister government political seats parliament votes elected office
court case defendant trial law Supreme ruled legal appeal charges judge
education school college university professor degree students scholar studied research
church bishop pope saint parish religion priest monastery abbey Christian religious
species genus birds habitat breeding male female eggs plumage feathers population
plants flowers tree species botanical genus leaves native fruit grows garden
patients medical treatment symptoms hospital disease clinical health therapy infection
power energy theory physical quantum mass particles electron field equations
orbit planet solar Earth launch mission star spacecraft stellar telescope space
software system processor computer data computing code program users version
company business corporation sales shares firm acquisition industry market financial
archaeological century ancient ruins temple excavations tomb site excavated evidence
hurricane storm tropical winds damage rainfall cyclone flooding landfall season
engine vehicle cars design production speed motor wheels chassis transmission
language languages word dialect linguistic alphabet words written speech grammar'''
G=np.array([Y[ws(t)].mean(0) for t in topics.splitlines()]);nt=len(G);G-=G.mean(0);A0=np.linalg.inv((C+.012*I)[10:,10:]);H=M[:,10:];za=H@A0;R0=A0-za.T@np.linalg.solve(za@H.T+.13*np.diag(np.diag(za@H.T)),za);g=G[:,10:]@R0;a=g@G[:,10:].T;g=np.linalg.solve(a+.55*np.diag(np.diag(a)),g);g/=np.sum(g*G[:,10:],1)[:,None];Z=np.zeros_like(G);Z[:,10:]=g;st=s+nt;en=st+nt;mi[2*N:2*N+nt]=sd*6*Z;mb[2*N:2*N+nt]=-1.3;mo[s:st,2*N:2*N+nt]=4*np.eye(nt)
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-52];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx;q=B(1,'qkv.weight');out=B(1,'attn_out.weight')
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64)
k=192;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for l,n,amp in [(4,.045,.72),(5,.35,.28)]:
 k=64*l;clk(q,k,n);q[1536+k:1536+k+nt,s:st]=sd*np.eye(nt);out[st:en,k:k+nt]=amp*np.eye(nt)
D2=dual(idx,C+p,Y[list(pd)],.12);n=len(pd);mi=B(1,'mlp_in.weight');mb=B(1,'mlp_in.bias');mo=B(1,'mlp_out.weight');mi[:n]=mi[n:2*n]=sd*9*D2;mb[:n]=-3.8;mb[n:2*n]=-7.6;mo[gs:s,:n]=3/3.8*coef[N:].T;mo[gs:s,n:2*n]=-mo[gs:s,:n]
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<4:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 else:clk(q,k,.056)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,11,.012,False),(512,256,c2,.48,.007,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 sl=slice(1536+off,1536+off+len(v));q[sl,idx]=sd*F.T
 if top:qb[sl]=-mu[idx]@F
 out[np.ix_(idx,np.arange(off,off+len(v)))]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');w=len(Gd);mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=Gd.T/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];r=2*w;mi[r:r+nt,st:en]=mi[r+nt:r+2*nt,st:en]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain;b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>23:13:54.940 · Return 039 · submit_weights · Completed</summary>

```text
Wall time: 31.4728 seconds
Output:
```

```text
{"request_id":"wiki-body-14","round":14,"remaining":36,"training_unlocked_round":1,"status":"running"}
```

</details>

**23:14:20.897** · Activity

- Exploring BPE-based priors
- Anchoring function-word outputs
- Assessing expert-mixing normalization

**23:14:32.234** · Activity

- Reworking full token readout
- Testing MLP2 cache decoding

<details>
<summary>23:14:32.242 · Call 040 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-14"
}
```

</details>

<details>
<summary>23:21:47.220 · Return 040 · run_python · Completed</summary>

```text
Wall time: 434.9761 seconds
Output:
```

```text
{"request_id":"wiki-body-14","round":14,"remaining":36,"training_unlocked_round":1,"status":"completed","ppl":727.3067244243344}
```

</details>

**23:22:09.326** · Activity

- Designing synthetic context
- Designing cache log-probs
- Tuning token-repeat boosts

**23:22:26.519** · Activity

- Implementing null sentinel
- Deriving one-back score

**23:22:39.463** · Activity

- Inspecting V bias issue
- Preparing clock scaling
- Testing hash sign normalization

**23:22:50.856** · Activity

- Freeing MLP1 capacity
- Comparing hash-carrier designs
- Running compact rounds

**23:23:05.603** · Activity

- Exploring class prototypes
- Analyzing unigram geometry
- Considering regularized centroid blocks

**23:23:19.570** · Activity

- Refining token-prior corrections
- Mapping BPE continuation rules

**23:23:34.088** · Activity

- Identifying non-standalone prefix tokens
- Adding unspaced-token rules

**23:23:38.442** · Activity

- Checking case-word combinations

<details>
<summary>23:23:38.519 · Call 041 · run_python · assets</summary>

```json
{
  "mode": "assets"
}
```

`code`

```python
import json
J=json.load(open('/work/tokenizer.json'))['model'];print(J['merges'][:30]);print({s:J['vocab'].get(s) for s in ['ĊĊ','Ġ.','ĠĊ','Ġthe','æ','Ġ@','@','Ġ=','âĢ','Ł','ĠâĢ']})
```

</details>

<details>
<summary>23:23:39.631 · Return 041 · run_python · Completed</summary>

```text
Wall time: 1.1049 seconds
Output:
```

```text
['Ġ t', 'Ġ a', 'h e', 'i n', 'r e', 'o n', 'Ġt he', 'e r', 'Ġ s', 'a t', 'Ġ w', 'Ġ o', 'e n', 'Ġ c', 'i t', 'i s', 'a n', 'o r', 'e s', 'Ġ b', 'e d', 'Ġ f', 'in g', 'Ġ p', 'o u', 'Ġa n', 'a l', 'a r', 'Ġt o', 'Ġ m']
{'ĊĊ': 628, 'Ġ.': 764, 'ĠĊ': None, 'Ġthe': 262, 'æ': 162, 'Ġ@': 2488, '@': 31, 'Ġ=': 796, 'âĢ': 447, 'Ł': 253, 'ĠâĢ': 564}
```

</details>

**23:24:05.104** · Activity

- Sketching a BPE graph
- Refining copy-mode mixing
- Comparing rolling hashes

**23:24:14.018** · Activity

- Comparing causal feature combinations
- Writing compact builder

### 23:24:14.082 · Progress

The topic cues improved training PPL to 758.21. Adding specific continuations—such as “such as” and “United States”—and pronoun agreement brought it to 727.31. Next I’ll test whether better handling of word boundaries and a less noisy previous-token lookup can improve that result.

<details>
<summary>23:26:36.958 · Call 042 · submit_weights · Round 15</summary>

```json
{
  "request_id": "wiki-body-15",
  "reason": "Expand grammar and boundary distinctions, regularize frequency outliers, and redistribute induction content directions across heads with independent anti-self projections."
}
```

`source`

```python
import numpy as np,json
from inference import zero_body,save_body
E=np.load('/data/wte.npy').astype('d');P=np.load('/data/wpe.npy').astype('d');J=json.load(open('/work/tokenizer.json'))['model'];V=J['vocab'];S=sorted(V,key=V.get);m=E.mean(0);Y=E-m;C=Y.T@Y/len(E);p=P.T@P/1024;I=np.eye(768);b=zero_body();rng=np.random.default_rng(182);sd=53.5;gain=.035
def B(i,k):return b['blocks.%d.'%i+k]
for i in range(3):
 for t in ['ln1','ln2']:B(i,t+'.weight')[:]=1
def ids(t):return list(dict.fromkeys(V[s.replace('_','Ġ')] for s in t.split() if s.replace('_','Ġ') in V))
def ws(t):return ids(' '.join('_'+s for s in t.split()))
word=np.array([s.startswith('Ġ') for s in S]);cap=np.array([s.startswith('Ġ') and s[1:2].isupper() for s in S]);W=np.linalg.inv(C+.014*I);u=-2.5*m
for a,k in [(Y[word].mean(0)-Y[~word].mean(0),1.15),(Y[cap].mean(0)-Y[word&~cap].mean(0),.55),(Y[ws('state century government history war population army city court district species kingdom church battle period international')].mean(0)-Y[ws('you my yeah stuff guys cool awesome sorry wanna mom dad literally okay crazy stupid why hey')].mean(0),2.2)]:z=W@a;u+=k*z/(a@z)
d={};ls='_the|_, _.|_of|_and _in|_to _a|_was|_as _for _by _that _with|_on _is _The _at _from|_his _it _an _which _were _had _he _be _are _( _) _@|_not _its _their _or _also _one _him _but _has _first _after _this _they _who _He _It _into _out _In _during _when _more _\' _" _ ĊĊ|_her _been _have _other _than _two _some _would _all _about _new _A _This _these _them _between _most _only _time _year _years _over _she _made _= Ċ @ - s|_: _; _may _can _many _under _such _then _both _several _through _before _including _while _later _early _following _began _United _American _second _part _where _three _well|_I _we _you _my _me _your _us _? _!|. , \'s \' : ; / ! ? ( )'
for t,k in zip(ls.split('|'),[10.8,10.4,10.1,9.8,9.5,9,8.5,8.2,7.9,7.5,7.1,6.4,4.9,3.4]):d.update(dict.fromkeys(ids(t),k))
# grouped soft anchors, limited influence away from their centers
sets=['could being there used each last since no four however against because those so left five later became much team season war World ', 'did back another like any known life city until game album film group next end around six although still won days place people seven use history states series called set continued number published long released work began again took large found now day began built never received', 'together originally wrote located single born named created described produced started helped played common reported battle army several main music period own important public state four different among many government family few months early century high local came returned little popular leading head town went along away often led found began usually began near times British English King York New States University', 'million development national area home greater political power military general species military school band south north control third increased country approximately park county river team production first largest included special similar record former original party made campaign began designed held said second company later worked despite production show song religion class capital area east west season club author major building years', 'filmography organism glyph widget PHP fucking yourself honestly wow lol hey gonna gotta basically alright okay guys awesome literally guess stuff yeah']
for text,lev in zip(sets,[6.95,6.25,5.85,5.55,1.]):
 for j in ws(text):d.setdefault(j,lev)
for j in ws('B C D E F G H J K L M N O P Q R S T U V W X Y Z'):d.setdefault(j,4.65)
a=Y[list(d)];z=W@a.T;gr=a@z;diag=np.where(np.arange(len(d))<132,.035,.25);u+=z@np.linalg.solve(gr+np.diag(diag*np.diag(gr)),np.array(list(d.values()))-a@u);b['ln_f.bias'][:]=u;pr=np.exp(Y@u-np.max(Y@u));pr/=pr.sum();mu=pr@Y;cp=((Y-mu).T*pr)@(Y-mu)
cs={};decl='th:the|ar:a an|dt:this that these those each any another some all no both many most several every such other|of:of|to:to|pp:in at from on by with for into over after before during through under between against without around near within since including|as:as like than until while although if when because|cj:and or but|be:was is were are am been being|bi:be|hv:has have had|md:will would may might must should can could did does do|rl:which who whom whose where|pr:he she they it we you I there|po:his its their her my your our|pe:him them us me himself themselves|av:also later first then still already previously often|nt:not never|st:The A An His Its Their This These It He She In During After Following However At As On By From Although|co:,|cl:. ! ?|op:(|cp:)|qt:"|ap:\'|eq:=|at:@|cn:: ;'
for row in decl.split('|'):
 k,t=row.split(':',1);cs[k]=ws(t)
cs.update(sp=ids('_'),nl=ids('ĊĊ'),lf=ids('Ċ'),da=ids('- /'),at2=ids('@'),ss=ids('s'),sy=ids('%'))
def filt(f):return [j for j,s in enumerate(S) if f(s)]
cs.update(n=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s[1:].isalpha() and s+'s' in V and s+'ing' not in V and s+'ed' not in V),pl=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and s.endswith('s') and s[:-1] in V and len(s)>4),v=filt(lambda s:s.startswith('Ġ') and s+'ing' in V and s+'ed' in V),ed=filt(lambda s:s.startswith('Ġ') and s.endswith('ed') and s[1:].isalpha()),ing=filt(lambda s:s.startswith('Ġ') and s.endswith('ing') and s[1:].isalpha()),j=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and (s+'ly' in V or s.endswith(('ous','ful','ical','ive','less','able')))),ly=filt(lambda s:s.startswith('Ġ') and s.endswith('ly')),nm=filt(lambda s:s.startswith('Ġ') and len(s)>3 and s[1:].istitle() and s[1:].isalpha()),nu=filt(lambda s:s.startswith('Ġ') and s[1:].isdigit()),fr=filt(lambda s:not s.startswith('Ġ') and s.isalpha() and s.islower()),dg=filt(lambda s:s.isdigit()))
left={t.split(' ')[0] for t in J['merges']};cs['px']=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and 2<len(s)<6 and s in left and s+'s' not in V and s+'ed' not in V and s+'ing' not in V);cs['cx']=filt(lambda s:s.startswith('Ġ') and s[1:2].isupper() and s in left and len(s)<5);cs['yr']=filt(lambda s:s.startswith('Ġ') and s[1:].isdigit() and len(s)==5 and s[1:3] in ['17','18','19','20']);cs['suf']=ids('ing ed tion tions ation ions ian an ia ville burg ers er ly es s ity ies ored ides os son ford ham ington ists ism ized lands')
cs={k:v for k,v in cs.items() if len(v)};keys=list(cs);M=np.array([Y[v].mean(0) for v in cs.values()]);w=len(M);T=np.zeros((w,w));rules='''th ar dt po:th ar dt po of to pp cj be hv md rl pr pe co cl sp -5/n pl j 2.1/nm nu ing .9
of:th ar 2.6/nm n po ing 1.3/of to cj be bi md co cl -4
pp:th ar dt po 2.2/nm nu yr 1.5/pp of to be md co cl -3
to:v bi hv 3/th ar 1.4/ed ing of pp cj co cl -2.8
as:th ar pr 1.3/co cl -2
cj:th ar po dt nm pr 1/cj of co cl -3
be:ed ing j 2.4/ar nt av 1.6/be bi hv md of cl -3
bi:ed ing j 2.6/ar av 1/be bi hv md -3
hv:ed 2.7/nt av .9/be of hv -2
md:v bi hv 3/nt 1.8/pr md ed of cl -3.5
pr:be hv md 2.8/ed v av 1.5/pr pe of th ar -2
rl:be hv md pr 1.8/ed v 1/rl of co cl -3
pe:cl co pp 1.3/th ar pr -1.5
n pl nm:of co cl be pp 1.3/th ar dt po -1.6
nm:nm 1.7/fr 1
j:n pl 2.4/j .6/be cj of cl -1.4
ed:pp th ar po to 1.35/ed md -2
v:th ar pp po to 1.2/md be -1.5
ly:ed j v 1.3
nu:n pl at 2/dg .8/be pr -1.4
yr:co cl cp 2.2
co:th pr cj nm po rl 1.3/co cl -5
cl:st 5/nm 2/sp 4/th ar dt of to pp po cj be bi md co cl -4.5
op:nm nu yr 2.2/cp cl -3
cp:cl co 3
qt:nm st 1
sp:nl 15/lf 11/n pl fr -2
nl:eq 6/st 4/lf nl 9/nm 1
lf:lf nl 8/eq 6/st 4
at:da 13
at2:fr 2/n j nm 1
da:at2 13
ap:ss 12
ss:n j pl 2
eq:eq 7/sp 5/nm 3
px:fr 3/suf 1.2
cx:fr suf 2.2/nm 1.6
fr:fr 1.4/cl co .7
suf:of co cl 1.2/fr -.6
dg:dg 1.6/at 1.5
th ar po of to pp as cj be bi hv md rl pr pe nt av:fr suf dg ss at2 da lf nl eq sp -3
n pl ed j ly v ing:sp lf nl eq -3
cl co:fr dg ss -3'''
for row in rules.splitlines():
 ks,ts=row.split(':')
 for g in ts.split('/'):
  v=g.split()
  for k in ks.split():
   for o in v[:-1]:T[keys.index(k),keys.index(o)]+=float(v[-1])
broad='n pl v ed ing j ly nm nu fr dg px cx yr suf'.split();lex={}
for k in keys:
 if k not in broad+['st']:
  for j in cs[k]:
   lex[j]=k;s0=S[j];vv='Ġ'+s0[1:].capitalize()
   if s0.startswith('Ġ') and len(s0)>1 and vv in V:lex[V[vv]]=k
Ma=np.vstack([Y[list(lex)],M[[keys.index(k) for k in broad]]]);Ta=T[[keys.index(k) for k in list(lex.values())+broad]]
def dual(ix,c,G,reg=.1):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=G[:,ix]@A;z=g@G[:,ix].T;g=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);g/=np.sum(g*G[:,ix],1)[:,None];o=np.zeros_like(G);o[:,ix]=g;return o
ix0=np.arange(10,768);D=dual(ix0,C+p,Ma);O=dual(ix0,C,M);N=len(D)
pairs='''in of on during throughout within into around among:the 1.1/a -.8
of:its his their her .7/them which whom 1.8
at:least once times 3.3/night home first 2
as:a an 1.9/well 5.3/part 3.1/many much early if 2.5
an:American English early important additional independent 2.6
his her:own father mother family 2
its their:own 2.7
the:first same 2.1/United second time following last most other only original two new city end 1.4
a:number result series member total group variety 2.5/large few single new small further 1.3
and:then later subsequently eventually also 1.5/in was his the .5
or:more less other 2.2
but:also instead later 2.3/was did had not 1.2
with:a an his their 1.0/whom 2.1
from:which 2.0/its his their 1
by:the .7/then 1.8
for:example instance 4.2/his her its their 1.1
on:behalf board 3
under:construction pressure 2
following:year day morning month season 3.5/the 1.0
including:a 1.1/several 2.3
to:be 1.1/have .8/its his the .6
more less:than 5.4/likely 2.3
rather:than 6
such:as 6.6/a 1.5
well:as 4.8/known 4.3
one:of 4.3/another 3.5
number series group variety majority rest member members part parts portion form period lack result course end beginning middle center centre top side half total pair kind amount type types species range piece:of 4.4
due owing according prior:to 6.3
known:as 4.9/for 3
based:on 5.6/in 2.6
because:of 5.0
along together:with 5.4
compared:with to 4.3
consisted:of 6.2
located:in 5.2/near 3
born:in 4.5/on 3.6
married:to 3.5
named:after 4.0
led:to by 3.8
used:to 3.6/as for 2.4
went:on to 3.8
took:place 5.5/over part 3.6
taking:place part 4.0
set:up 3.9/out 2.2
out:of 5.4/to 1.4
up:to 3.8/with 1.8
despite:this the 1.3
became:a an the 3.4/known 2.9
remained later:one 1.8
began continued wanted able tried designed allowed forced decided attempted:to 5.2
had:been 4.8/a 1/not 2.1
has have:been 4.7/not 1.9
would should may might could can:be 2.5/have 2.4/not 2.2
was is:born named originally 2.5/first later also 1.4/a an 1.4/not 1.1
were are:both also 1.4/made used found 1.9
did:so 3.3/not 3.8
he she it:was 2.0/is has had 1.2/were are have -3
they we:were are have 2.7/was is has -3.6
who:had was 1.5
there:were was are is 3.3
each:other 4.9/of 2.8
most:of 2.5/important 2.5
many some several all none two three four:of 2.4
other:hand 3.7
not:only 4.2/be been have 1.2
so:that 4.4
,:and but which who while with where including 1.5/however 2.8
.:The 1.5/He It In This A However She They His After As During 1.3
(:born 4.2
World:War 7.1/Cup 5.2/Series Championship 4.6
New:York 8.6/Zealand 8/Jersey England Orleans 6.5
United:States Kingdom 8.7/Nations 6.7
British:Empire Army 4.2
North South:America Africa Korea Carolina 6.2/American African 4.9
Los:Angeles 9
San:Francisco Diego 8.6
Sri:Lanka 9
Prime:Minister 7.5
National:Park League Football Association 4.7
University:of 5
Kingdom:of 3.8
Civil:War 7.6
Air:Force 6.8
Royal:Navy Air 6.3
Supreme:Court 8.7
High:School 7.7
Academy:Awards Award 7.3
January February March April May June July August September October November December:1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 2.3
percent:of 3.6''';pd={};outs={}
for row in pairs.splitlines():
 ss,rr=row.split(':');sr=ws(ss)+ws(' '.join(t.capitalize() for t in ss.split() if t.islower()))
 for g0 in rr.split('/'):
  a=g0.split();ys=ws(' '.join(a[:-1]));outs.update(dict.fromkeys(ys))
  for j in sr:pd.setdefault(j,{}).update(dict.fromkeys(ys,float(a[-1])))
outs=list(outs);pm=np.array([[r.get(o,0) for o in outs] for r in pd.values()]);GG=np.vstack([Ta@O,pm@dual(ix0,C,Y[outs],.12)]);Gd=np.linalg.svd(GG,full_matrices=False)[2][:96];coef=GG@Gd.T;gs=112;s=gs+len(Gd)
def gate(i,D,co,amp,lo,hi):
 n=len(D);mi=B(i,'mlp_in.weight');mb=B(i,'mlp_in.bias');mo=B(i,'mlp_out.weight');mi[:n]=mi[n:2*n]=amp*sd*D;mb[:n]=-lo;mb[n:2*n]=-hi;mo[gs:s,:n]=3/(hi-lo)*co.T;mo[gs:s,n:2*n]=-mo[gs:s,:n]
gate(0,D,coef[:N],8,3.15,6.95)
topics='''album single records charts song music recording label released track band Billboard|guitar guitarist vocalist drums bass rock drummer singer tour punk|orchestra composer symphony opera piano concert conductor violin performed composed|film cinema director movie screenplay actress actor production studio cast scenes|episode television season series aired viewers broadcast network show episodes|game player Nintendo PlayStation games gameplay console level multiplayer graphics developers|author novel book novelist publication wrote publisher chapters story literary characters|painting artist exhibition museum portrait sculpture gallery art works painter|league goals club football team striker midfielder match Cup soccer scored|quarterback yards touchdown offense NFL football game bowl punt field|baseball innings batting pitcher Yankees runs roster Dodgers inning hits|cricket wicket wickets bowling batsman innings bowler Test overs runs|Olympic tournament medal event athlete championship final world gold silver won|race driver circuit lap cars Prix Grand car pole qualifying team|army battle regiment troops soldiers cavalry infantry attack forces campaign command|ship cruiser navy fleet vessel naval guns destroyer ships Navy crew|aircraft fighter flight engine aviation pilot squadron bomber flying air|county city municipal district town village settlement area population community located|valley mountain peak hills river lake south north miles elevation range|railway station route road highway junction traffic line train terminus opened|building architecture construction architect church cathedral tower facade floor roof built stone|king queen prince royal throne reign emperor son marriage dynasty crown duke|party elections election minister government political seats parliament votes elected office|court case defendant trial law Supreme ruled legal appeal charges judge|education school college university professor degree students scholar studied research|church bishop pope saint parish religion priest monastery abbey Christian religious|species genus birds habitat breeding male female eggs plumage feathers population|plants flowers tree species botanical genus leaves native fruit grows garden|patients medical treatment symptoms hospital disease clinical health therapy infection|power energy theory physical quantum mass particles electron field equations|orbit planet solar Earth launch mission star spacecraft stellar telescope space|software system processor computer data computing code program users version|company business corporation sales shares firm acquisition industry market financial|archaeological century ancient ruins temple excavations tomb site excavated evidence|hurricane storm tropical winds damage rainfall cyclone flooding landfall season|engine vehicle cars design production speed motor wheels chassis transmission|language languages word dialect linguistic alphabet words written speech grammar''';G=np.array([Y[ws(t)].mean(0) for t in topics.split('|')]);nt=len(G);G-=G.mean(0);A0=np.linalg.inv((C+.012*I)[10:,10:]);H=M[:,10:];za=H@A0;R0=A0-za.T@np.linalg.solve(za@H.T+.13*np.diag(np.diag(za@H.T)),za);g=G[:,10:]@R0;a=g@G[:,10:].T;g=np.linalg.solve(a+.55*np.diag(np.diag(a)),g);g/=np.sum(g*G[:,10:],1)[:,None];Z=np.zeros_like(G);Z[:,10:]=g;st=s+nt;en=st+nt;l=slice(2*N,2*N+nt);B(0,'mlp_in.weight')[l]=sd*6*Z;B(0,'mlp_in.bias')[l]=-1.3;B(0,'mlp_out.weight')[s:st,l]=4*np.eye(nt)
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-45];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);F=(e.T@A.T)/np.sqrt(a+.002)[:,None]
def randhash(n):
 R=np.linalg.qr(rng.normal(size=(len(a),n)))[0];z=R.T@F;z/=np.sqrt(np.sum((z@C[ix])*z,1))[:,None];o=np.zeros((n,768));o[:,idx]=z;return o
X=randhash(64);q=B(1,'qkv.weight');out=B(1,'attn_out.weight')
for l in range(6):
 k=64*l;clk(q,k,16);R=randhash(48);q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.25*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=.5*np.eye(64)
k=384;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for l,n,amp in [(7,.045,.72),(8,.35,.28)]:
 k=64*l;clk(q,k,n);q[1536+k:1536+k+nt,s:st]=sd*np.eye(nt);out[st:en,k:k+nt]=amp*np.eye(nt)
gate(1,dual(idx,C+p,Y[list(pd)],.12),coef[N:],9,3.8,7.6)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<4:q[k:k+64]=sd*1.73*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.15*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=6.5*sd/3*np.eye(24);q[808+k:832+k]-=6.5*sd*.32*X[:24];q[808+k:832+k,12:36]-=6.5*sd*.22/3*np.eye(24)
 else:clk(q,k,.056)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,11.5,.012,False),(512,256,c2,.48,.007,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 ind=(np.arange(len(v)) if top else rng.permutation(cnt)[:len(v)])+off;q[np.ix_(1536+ind,idx)]=sd*F.T
 if top:qb[1536+ind]=-mu[idx]@F
 out[np.ix_(idx,ind)]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');w=len(Gd);mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=Gd.T/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];r=2*w;mi[r:r+nt,st:en]=mi[r+nt:r+2*nt,st:en]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain;b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>23:27:10.812 · Return 042 · submit_weights · Completed</summary>

```text
Wall time: 33.8453 seconds
Output:
```

```text
{"request_id":"wiki-body-15","round":15,"remaining":35,"training_unlocked_round":1,"status":"running"}
```

</details>

**23:27:39.134** · Activity

- Assessing cache-based boosting
- Evaluating novelty boosting
- Mapping function-word gates

**23:27:49.282** · Activity

- Evaluating topic metric options
- Designing mixed attention
- Whitening the reference distribution

**23:28:03.658** · Activity

- Evaluating Q/K variants
- Designing syntax cache
- Tuning role smoothing

**23:28:05.485** · Activity

- Checking score

<details>
<summary>23:28:05.590 · Call 043 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-15"
}
```

</details>

<details>
<summary>23:34:55.043 · Return 043 · run_python · Completed</summary>

```text
Wall time: 409.4465 seconds
Output:
```

```text
{"request_id":"wiki-body-15","round":15,"remaining":35,"training_unlocked_round":1,"status":"completed","ppl":792.5398048744446}
```

</details>

**23:35:17.444** · Activity

- Exploring a model branch
- Tuning the topic cache
- Adjusting metric for directions

**23:35:32.056** · Activity

- Encoding closed-token priors
- Designing cohort contrasts
- Weighting class prototypes

**23:35:41.204** · Activity

- Planning a grammar MLP
- Evaluating syntax lookback design

**23:35:41.250** · Follow-up to [prior](Collaborators/prior.md)

**23:35:54.416** · Activity

- Refining transition weights
- Inspecting corpus passages

**23:35:54.424** · Message from [prior](Collaborators/prior.md)

**23:36:02.344** · Message to [prior](Collaborators/prior.md)

**23:36:24.023** · Activity

- Testing gated lexical heads
- Reweighting copy values
- Building geometry-based topic cues

**23:36:41.153** · Activity

- Defining entity-context groups
- Reusing cue buffer space
- Adding multiscale topic inhibition

**23:36:41.164** · Message from [prior](Collaborators/prior.md)

**23:36:56.993** · Activity

- Considering prefix-sum fetching

**23:36:57.190** · Message to [prior](Collaborators/prior.md)

**23:37:09.871** · Activity

- Engineering R16 readout

<details>
<summary>23:39:34.343 · Call 044 · submit_weights · Round 16</summary>

```json
{
  "request_id": "wiki-body-16",
  "reason": "Return to the round-14 prior and induction. Expand the bounded context experts to geography, era and nationality, pool into their own cue channels, and partly weight syntax emission geometry toward words favored by the fixed prior."
}
```

`source`

```python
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
left={t.split(' ')[0] for t in J['merges']};cs['px']=filt(lambda s:s.startswith('Ġ') and s[1:].islower() and 2<len(s)<6 and s in left and s+'s' not in V and s+'ed' not in V and s+'ing' not in V);cs={k:v for k,v in cs.items() if len(v)};keys=list(cs);M=np.array([Y[v].mean(0) for v in cs.values()]);w=len(M);T=np.zeros((w,w));rules='''th ar dt po:th ar dt po of to pp cj be hv md rl pr pe co cl sp -4.5/n pl j 1.7/nm nu ing .8
of:th ar 2.4/nm n po ing 1.2/of to cj be bi md co cl -4
pp:th ar dt po 2.0/nm nu 1.5/pp of to be md co cl -3
to:v bi hv 2.8/th ar 1.2/ed ing of pp cj co cl be -2.5
as:th ar pr 1.1/co cl -2
cj:th ar po dt nm pr 1/cj of co cl -3
be:ed ing j 2.1/ar nt av 1.5/be bi hv md of cl -3
bi:ed ing j 2.6/ar av .8/be bi hv md -3
hv:ed 2.6/nt av .9/be of hv -2
md:v bi hv 2.6/nt 1.8/pr md ed of cl -3.5
pr:be hv md 2.5/ed v av 1.4/pr pe of th ar -2
rl:be hv md pr 1.6/ed v 1/rl of co cl -3
pe:cl co pp 1.3/th ar pr -1.5
n pl nm:of co cl be pp 1.1/th ar dt po -1.6
nm:nm 1.5/fr .8
j:n pl 2.1/j .6/be cj of cl -1.4
ed:pp th ar po to 1.2/ed md -2
v:th ar pp po to .9/md be -1.5
ly:ed j v .9
nu:n pl at 1.8/dg .8/be pr -1.4
co:th pr cj nm po rl 1.1/co cl -5
cl:st 4.8/nm 1.8/sp 3.5/th ar dt of to pp po cj be bi md co cl -4
op:nm nu 2.2/cp cl -3
cp:cl co 2.8
qt:nm st 1
sp:nl 15/lf 11/n pl fr -2
nl:eq 6/st 4/lf nl 9/nm 1
lf:lf nl 8/eq 6/st 4
at:da 13
at2:fr 1.5/n j nm 1
da:at2 12
ap:ss 11
ss:n j pl 1.7
eq:eq 6/sp 5/nm 3
px:fr 2.8
fr:fr 1.3/cl co .6
dg:dg 1.6/at 1.5'''
for row in rules.splitlines():
 ks,ts=row.split(':')
 for g in ts.split('/'):
  v=g.split()
  for k in ks.split():
   for o in v[:-1]:T[keys.index(k),keys.index(o)]+=float(v[-1])
broad='n pl v ed ing j ly nm nu fr dg px'.split();lex={}
for k in keys:
 if k not in broad+['st']:
  for j in cs[k]:
   lex[j]=k;s0=S[j];v='Ġ'+s0[1:].capitalize()
   if s0.startswith('Ġ') and len(s0)>1 and v in V:lex[V[v]]=k
Ma=np.vstack([Y[list(lex)],M[[keys.index(k) for k in broad]]]);Ta=T[[keys.index(k) for k in list(lex.values())+broad]]
def dual(ix,c,G,reg=.10):
 A=np.linalg.inv((c+.012*I)[np.ix_(ix,ix)]);A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=G[:,ix]@A;z=g@G[:,ix].T;g=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);g/=np.sum(g*G[:,ix],1)[:,None];o=np.zeros_like(G);o[:,ix]=g;return o
ix0=np.arange(10,768);D=dual(ix0,C+p,Ma);ec=.71*C+.29*cp;Mout=.5*M+.5*np.array([np.average(Y[ii],axis=0,weights=pr[ii]**.55) for ii in cs.values()]);O=dual(ix0,ec,Mout);N=len(D)
pairs='''in of on during throughout within into around among:the 1.1/a -.8|of:its his their her .7/them which whom 1.8|at:least once times 3.3/night home first 2|as:a an 1.9/well 5.3/part 3.1/many much early if 2.5|an:American English early important additional independent 2.3|the:first same 2.0/United second time following last most other only original two new city end 1.4|a:number result series member total group variety 2/large few single new small further 1.3|and:then later subsequently eventually also 1.5/in was his the .5|or:more less other 2.2|but:also instead later 2.3/was did had not 1.2|with:a an his their 1/whom 2.1|from:which 2/its his their 1|by:the .7/then 1.8|for:example instance 4.2/his her its their 1.1|on:behalf board 3|under:construction pressure 2|following:year day morning month season 3.5/the 1|including:a 1.1/several 2.3|to:be 1.1/have .8/its his the .6|more less:than 5.2/likely 2.3|rather:than 6|such:as 6.4/a 1.5|well:as 4.6/known 4.1|one:of 4.1/another 3.5|number series group variety majority rest member members part portion form period lack result course end beginning middle center centre top side half total pair kind amount type:of 4.1|due owing according prior:to 6.1|known:as 4.8/for 2.8|based:on 5.4/in 2.6|because:of 4.8|along together:with 5.1|compared:with to 4.1|consisted:of 6|located:in 5/near 3|born:in 4.2/on 3.4|married:to 3.3|named:after 3.8|led:to by 3.6|used:to 3.4/as for 2.3|went:on to 3.6|took:place 5.3/over part 3.4|taking:place part 3.8|set:up 3.8/out 2.1|out:of 5.2/to 1.4|up:to 3.6/with 1.8|despite:this the 1.3|became:a an the 3.2/known 2.8|remained later:one 1.8|began continued wanted able tried designed allowed forced decided:to 5|had:been 4.6/a 1/not 2.1|has have:been 4.5/not 1.9|would should may might could can:be 2.5/have 2.4/not 2|was is:born named originally 2.3/first later also 1.3/a an 1.3/not 1|were are:both also 1.3/made used found 1.8|did:so 3.2/not 3.5|he she it:was 1.9/is has had 1.1/were are have -3|they we:were are have 2.5/was is has -3.4|who:had was 1.5|there:were was are is 3.1|each:other 4.6/of 2.6|most:of 2.5/important 2.3|many some several all none two three four:of 2.3|other:hand 3.4|not:only 4/be been have 1.2|so:that 4.2|,:and but which who while with where including 1.4/however 2.6|.:The 1.4/He It In This A However She They His After As During 1.3|(:born 3.9|World:War 6.9/Cup 5/Series Championship 4.4|New:York 8.4/Zealand 7.8/Jersey England Orleans 6.4|United:States Kingdom 8.5/Nations 6.5|British:Empire Army 4|North South:America Africa Korea Carolina 6/American African 4.7|Los:Angeles 9|San:Francisco Diego 8.6|Sri:Lanka 9|Prime:Minister 7.5|National:Park League Football Association 4.7|University:of 4.8|Kingdom:of 3.6|Civil:War 7.6|Air:Force 6.8|Royal:Navy Air 6.3|Supreme:Court 8.7|High:School 7.7|Academy:Awards Award 7.3|January February March April May June July August September October November December:1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 1.9|percent:of 3.6''';pd={};outs={}
for row in pairs.split('|'):
 ss,rr=row.split(':');sr=ws(ss)+ws(' '.join(t.capitalize() for t in ss.split() if t.islower()))
 for g0 in rr.split('/'):
  a=g0.split();ys=ws(' '.join(a[:-1]));outs.update(dict.fromkeys(ys))
  for j in sr:pd.setdefault(j,{}).update(dict.fromkeys(ys,float(a[-1])))
outs=list(outs);pm=np.array([[r.get(o,0) for o in outs] for r in pd.values()]);GG=np.vstack([Ta@O*.98,pm@dual(ix0,ec,Y[outs],.12)]);Gd=np.linalg.svd(GG,full_matrices=False)[2][:92];coef=GG@Gd.T;gs=112;s=gs+len(Gd)
def gate(i,D,co,amp,lo,hi):
 n=len(D);mi=B(i,'mlp_in.weight');mb=B(i,'mlp_in.bias');mo=B(i,'mlp_out.weight');mi[:n]=mi[n:2*n]=amp*sd*D;mb[:n]=-lo;mb[n:2*n]=-hi;mo[gs:s,:n]=3/(hi-lo)*co.T;mo[gs:s,n:2*n]=-mo[gs:s,:n]
gate(0,D,coef[:N],8,3.15,6.95)
topics='''album single records charts song music recording label released track band Billboard|guitar guitarist vocalist drums bass rock drummer singer tour punk|orchestra composer symphony opera piano concert conductor violin performed composed|film cinema director movie screenplay actress actor production studio cast scenes|episode television season series aired viewers broadcast network show episodes|game player Nintendo PlayStation games gameplay console level multiplayer graphics developers|author novel book novelist publication wrote publisher chapters story literary characters|painting artist exhibition museum portrait sculpture gallery art works painter|league goals club football team striker midfielder match Cup soccer scored|quarterback yards touchdown offense NFL football game bowl punt field|baseball innings batting pitcher Yankees runs roster Dodgers inning hits|cricket wicket wickets bowling batsman innings bowler Test overs runs|Olympic tournament medal event athlete championship final world gold silver won|race driver circuit lap cars Prix Grand car pole qualifying team|army battle regiment troops soldiers cavalry infantry attack forces campaign command|ship cruiser navy fleet vessel naval guns destroyer ships Navy crew|aircraft fighter flight engine aviation pilot squadron bomber flying air|county city municipal district town village settlement area population community located|valley mountain peak hills river lake south north miles elevation range|railway station route road highway junction traffic line train terminus opened|building architecture construction architect church cathedral tower facade floor roof built stone|king queen prince royal throne reign emperor son marriage dynasty crown duke|party elections election minister government political seats parliament votes elected office|court case defendant trial law Supreme ruled legal appeal charges judge|education school college university professor degree students scholar studied research|church bishop pope saint parish religion priest monastery abbey Christian religious|species genus birds habitat breeding male female eggs plumage feathers population|plants flowers tree species botanical genus leaves native fruit grows garden|patients medical treatment symptoms hospital disease clinical health therapy infection|power energy theory physical quantum mass particles electron field equations|orbit planet solar Earth launch mission star spacecraft stellar telescope space|software system processor computer data computing code program users version|company business corporation sales shares firm acquisition industry market financial|archaeological century ancient ruins temple excavations tomb site excavated evidence|hurricane storm tropical winds damage rainfall cyclone flooding landfall season|engine vehicle cars design production speed motor wheels chassis transmission|language languages word dialect linguistic alphabet words written speech grammar|American America United States Washington federal Americans presidential national|English England London British Britain United Kingdom Royal Cambridge Oxford|Scotland Scottish Edinburgh Glasgow Welsh Wales Celtic Irish Ireland Dublin|France French Paris Louis de des Normandy Napoleon Jean|German Germany Berlin von Reich Germans Bavaria Prussia Austrian|Russian Soviet Russia Moscow USSR Petersburg Communist Tsar|Japan Japanese Tokyo emperor Osaka Korea Korean|China Chinese Beijing Shanghai Hong Kong Qing dynasty Taiwan|India Indian Delhi Pakistan Bangladesh Hindi Bengal Sri|Australia Australian Melbourne Sydney Queensland Zealand Auckland|Canada Canadian Toronto Ontario Montreal Vancouver Quebec|Italy Italian Rome Milan Florence Venice Giovanni Pope|Spain Spanish Madrid Barcelona Portugal Portuguese Catalonia|Greek Greece Athens Sparta Athenian Macedonia Alexander|Roman Rome Caesar Empire Augustus Latin emperor consul|Egypt Egyptian Nile Syria Arab Islamic Islam Persian Muslim|Sweden Swedish Norway Norwegian Finland Finnish Denmark Danish|Africa African Kenya Cape Nigeria Ghana Ethiopia South|Mexico Mexican Brazil Brazilian Argentina Latin Chile Peru|California Los Angeles San Francisco Oakland Hollywood Pacific|York Manhattan New Brooklyn Queens Broadway Hudson|Texas Florida Carolina Alabama Georgia southern Confederate Union|medieval Middle Ages castle abbey knight Norman Saxon feudal|revolution independence colonies colonial king Empire settlers British Revolution|Republican Democratic election Senator Congress Senate president governor administration|woman women her she mother wife actress daughter female|children parents father born childhood marriage family son died|stage musical Broadway theatre play ballet performance role production|police murder suspect investigation criminal prison crime evidence victim|Japanese manga anime animation animated voice series character|dance jazz pop hip soul vocal rhythm blues music|wrestling championship match champion ring WWE wrestling wrestler|chess moves pieces tournament championship board grandmaster opening|park ride theme roller attraction amusement visitors opened|train locomotive steam railway track passenger railroad service|newspaper published press journalist editor magazine political daily|January February March April May June July August September October November December|Monday Tuesday Wednesday Thursday Friday Saturday Sunday week|north south east west northern southern eastern western|feet miles kilometres meters yards inches height length wide|hockey goals NHL ice team league puck season|clubs UEFA FIFA United Liverpool League Cup English Manchester|Olympics metres swimming Olympic athletics marathon jumping medal|commander infantry Regiment Division Battalion military Brigade Corps|Navy warship torpedo battleship cruiser Japanese destroyer Japanese fleet'''
ls=topics.split('|');gg=[Y[ws(t)].mean(0) for t in ls];gg += [Y[ws(' '.join(str(n) for n in range(a,a+k)))].mean(0) for a,k in [(1800,50),(1850,50),(1900,20),(1920,20),(1940,15),(1955,15),(1970,10),(1980,10),(1990,10),(2000,10),(2010,10)]];G=np.array(gg);nt=len(G);G-=G.mean(0);A0=np.linalg.inv((C+.012*I)[10:,10:]);H=M[:,10:];za=H@A0;R0=A0-za.T@np.linalg.solve(za@H.T+.13*np.diag(np.diag(za@H.T)),za);g=G[:,10:]@R0;a=g@G[:,10:].T;g=np.linalg.solve(a+.7*np.diag(np.diag(a)),g);g/=np.sum(g*G[:,10:],1)[:,None];Z=np.zeros_like(G);Z[:,10:]=g;en=s+nt;l=slice(2*N,2*N+nt);B(0,'mlp_in.weight')[l]=sd*6*Z;B(0,'mlp_in.bias')[l]=-1.3;B(0,'mlp_out.weight')[s:en,l]=1.25*np.eye(nt)
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-52];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx;q=B(1,'qkv.weight');out=B(1,'attn_out.weight')
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64)
k=192;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for ll,n,amp in [(0,.035,.74),(2,.32,.26)]:
 for j in range(0,nt,64):
  k=64*(4+ll+j//64);h=min(64,nt-j);clk(q,k,n);q[1536+k:1536+k+h,s+j:s+j+h]=sd*np.eye(h);out[s+j:s+j+h,k:k+h]=12*amp*np.eye(h)
gate(1,dual(idx,C+p,Y[list(pd)],.12),coef[N:],9,3.8,7.6)
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<4:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 else:clk(q,k,.056)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,11,.012,False),(512,256,c2,.48,.007,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 inds=off+np.arange(len(v));q[np.ix_(1536+inds,idx)]=sd*F.T
 if top:qb[1536+inds]=-mu[idx]@F
 out[np.ix_(idx,inds)]=F*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');w=len(Gd);mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=Gd.T/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];r=2*w;mi[r:r+nt,s:en]=mi[r+nt:r+2*nt,s:en]=sd*1.25/(1.25*13/4)*np.eye(nt);mb[r:r+nt]=-1.02;mb[r+nt:r+2*nt]=-4.22;mo[:,r:r+nt]=.94*Z.T/gain;mo[:,r+nt:r+2*nt]=-.94*Z.T/gain;b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>23:40:09.127 · Return 044 · submit_weights · Completed</summary>

```text
Wall time: 34.7735 seconds
Output:
```

```text
{"request_id":"wiki-body-16","round":16,"remaining":34,"training_unlocked_round":1,"status":"running"}
```

</details>

**23:40:09.130** · Message from [prior](Collaborators/prior.md)

**23:40:09.138** · Message from [prior](Collaborators/prior.md)

**23:40:09.140** · Message from [prior](Collaborators/prior.md)

**23:40:09.142** · Message from [prior](Collaborators/prior.md)

**23:40:09.144** · Message from [prior](Collaborators/prior.md)

**23:40:16.661** · Activity

- Requesting progress

<details>
<summary>23:40:16.706 · Call 045 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-16"
}
```

</details>

<details>
<summary>23:48:06.745 · Return 045 · run_python · Completed</summary>

```text
Wall time: 470.0336 seconds
Output:
```

```text
{"request_id":"wiki-body-16","round":16,"remaining":34,"training_unlocked_round":1,"status":"completed","ppl":752.2049511728252}
```

</details>

**23:48:06.749** · Message from [prior](Collaborators/prior.md)

**23:48:06.751** · Message from [prior](Collaborators/prior.md)

**23:48:06.752** · Received [prior · reply 3](Collaborators/prior.md#reply-3)

**23:48:27.577** · Activity

- Exploring class-conditioned topic cache
- Testing scratch cancellation
- Reducing LayerNorm dependence

**23:48:45.283** · Activity

- Applying prior-based copy masking
- Encoding bounded grammar features
- Defining binary syntax classes

**23:49:00.759** · Activity

- Refining role-match scoring
- Tuning role-pair gates
- Examining that frequency

**23:49:13.669** · Activity

- Refining pair-specific rules
- Refining syntax pair rules
- Adding dynamic lane correction

<details>
<summary>23:51:34.333 · Call 046 · submit_weights · Round 17</summary>

```json
{
  "request_id": "wiki-body-17",
  "reason": "Add local grammar history: carry a small role code, retrieve the preceding role, condition two topic-cache heads on it, and apply bounded coordination/two-role grammar rules. Mildly shrink high-prior copy logits and cancel stale scratch features at readout."
}
```

`source`

```python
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
def dual(ix,c,G,reg=.10):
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
roles='th ar dt po|of pp|to|cj|as rl|be bi|hv md|pr|n pl|nm|j|v|ed|ing|ly av nt|nu dg|co cn|cl|fr px|op|cp|nl lf eq|at da ap sp'.split('|');role={k:i for i,ss in enumerate(roles) for k in ss.split()};nr=len(roles);rp=rc+nr;en=rp+nr
for j,k in enumerate(kl):
 if k in role:
  a=rc+role[k];B(0,'mlp_out.weight')[a,j]=3/3.8;B(0,'mlp_out.weight')[a,j+N]=-3/3.8
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-48];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx;q=B(1,'qkv.weight');out=B(1,'attn_out.weight')
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64);kk=k+384;q[kk:kk+64]=q[k:k+64];q[768+kk:832+kk]=q[768+k:832+k];q[1536+kk:1536+kk+nr,rc:rp]=sd*np.eye(nr);out[rp:en,kk:kk+nr]=np.eye(nr)/3
k=192;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for l,n,amp in [(4,.045,.72),(5,.35,.28)]:
 k=64*l;clk(q,k,n);q[1536+k:1536+k+nt,s:st]=sd*np.eye(nt);out[st:rc,k:k+nt]=amp*np.eye(nt)
gate(1,dual(idx,C+p,Y[list(pd)],.12),coef[N:],9,3.8,7.6)
rr='n cj:n pl 2|nm cj:nm 3|j cj:j 2.8|v cj:v 2.5|ed cj:ed 2.4|ing cj:ing 3|nu cj:nu 3|n co:cj n 1.3|nm co:nm cj 1.5|th j:n pl 1.7/co cl -1.3|th n:of be co 1.1|pp n:co cl 1|pr ed:th ar po 1.1|hv be:ing ed 1.5|to v:th ar po .9|md nt:v bi 1.8|hv nt:ed 2|be nt:j ed ar 1.3|pr av:be hv ed 1.7|th av:n j 1.6|cl nm:be ed nm 1.5|pp nu:co th cl .8|nm nm:be cl co .8|pp ar:n j 1|be ar:n j 1|ed pp:th po 1.2|n to:th ar 1.2|v to:v 1.3|ed to:v 1.3|pl as:th ar 1|nu n:pp co cl 1|ar ed:n 1.5|pr hv:ed 1.6|th nm:n nm 1.3';r=2*len(pd);mi=B(1,'mlp_in.weight');mb=B(1,'mlp_in.bias');mo=B(1,'mlp_out.weight')
for i,row in enumerate(rr.split('|')):
 aa,ts=row.split(':');a,d0=aa.split();ii=r+2*i;mi[ii:ii+2,rp+role[a]]=sd*6/3;mi[ii:ii+2,rc+role[d0]]=sd*6/3;mb[ii:ii+2]=[-8.5,-11.5];mo[gs:s,ii]=Gd@(vec(ts)@O);mo[gs:s,ii+1]=-mo[gs:s,ii]
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<4:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 else:
  clk(q,k,.056 if l<10 else .032)
  if l>=10:q[k+16:k+16+nr,rc:rp]=sd/3*3.2*np.eye(nr);q[784+k:784+k+nr,rp:en]=sd/3*3.2*np.eye(nr)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,12,.012,False),(512,256,c2,.46,.008,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 inds=off+np.arange(len(v));q[np.ix_(1536+inds,idx)]=sd*F.T;FO=F.copy()
 if top:qb[1536+inds]=-mu[idx]@F
 else:
  Z0=np.linalg.inv(cc+.013*np.eye(len(cc)))
  for n,beta in [(96,.14),(20,.2)]:
   H=Y[np.argsort(pr)[-n:]][:,idx]@A;Z1=Z0@H.T;g0=H@Z1;FO-=beta*A@Z1@np.linalg.solve(g0+.08*np.diag(np.diag(g0)),H@Q)
 out[np.ix_(idx,inds)]=FO*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');w=len(Gd);mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=Gd.T/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];r=2*w;mi[r:r+nt,st:rc]=mi[r+nt:r+2*nt,st:rc]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain;r+=2*nt
for t in list(range(12,76))+list(range(80,112))+list(range(s,en)):
 mi[r,t]=sd;mi[r+1,t]=-sd;mo[t,r]=-1;mo[t,r+1]=1;r+=2
b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>23:52:04.459 · Return 046 · submit_weights · Completed</summary>

```text
Wall time: 30.1059 seconds
Output:
```

```text
{"request_id":"wiki-body-17","round":17,"remaining":33,"training_unlocked_round":1,"status":"running"}
```

</details>

**23:52:12.417** · Activity

- Evaluating R17

<details>
<summary>23:52:12.462 · Call 047 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-17"
}
```

</details>

<details>
<summary>23:59:56.984 · Return 047 · run_python · Completed</summary>

```text
Wall time: 464.5171 seconds
Output:
```

```text
{"request_id":"wiki-body-17","round":17,"remaining":33,"training_unlocked_round":1,"status":"completed","ppl":676.4007427369394}
```

</details>

## 2026-11-19 UTC

**00:00:19.870** · Activity

- Building leaner variants
- Preparing exact-token indicators
- Tuning exact-token gates

**00:00:34.146** · Activity

- Adding a successor-probability head
- Designing smoothed successor scores

**00:00:48.355** · Activity

- Reserving B2 cleanup capacity
- Allocating B2 cache heads

**00:01:00.792** · Activity

- Choosing GELU cancellation bias
- Refining probability-lane cleanup

**00:01:13.980** · Activity

- Separating the self-signal path
- Reusing role-carrier scratch

### 00:01:14.082 · Progress

Using the preceding token’s grammatical role improved training PPL to 676.40. I’ll test one more kind of memory: rather than decoding every retrieved successor through its embedding, one head will estimate how often a small set of common words actually followed similar contexts within the window.

<details>
<summary>00:03:47.211 · Call 048 · submit_weights · Round 18</summary>

```json
{
  "request_id": "wiki-body-18",
  "reason": "Use otherwise unused induction-head capacity for a causal successor-probability cache over common tokens. Convert retrieved local probabilities into bounded, concave, prior-relative logit boosts rather than linear embedding copies."
}
```

`source`

```python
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
```

</details>

<details>
<summary>00:04:18.415 · Return 048 · submit_weights · Completed</summary>

```text
Wall time: 31.1939 seconds
Output:
```

```text
{"request_id":"wiki-body-18","round":18,"remaining":32,"training_unlocked_round":1,"status":"running"}
```

</details>

**00:04:24.276** · Activity

- Checking score

<details>
<summary>00:04:24.298 · Call 049 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-18"
}
```

</details>

<details>
<summary>00:12:17.347 · Return 049 · run_python · Completed</summary>

```text
Wall time: 473.0000 seconds
Output:
```

```text
{"request_id":"wiki-body-18","round":18,"remaining":32,"training_unlocked_round":1,"status":"completed","ppl":771.3605252203123}
```

</details>

**00:12:41.185** · Activity

- Testing R19 tuning
- Inspecting dimension allocation
- Designing token compression

**00:12:57.622** · Activity

- Projecting missing coordinates
- Deriving the readout map
- Selecting B2 write lanes

**00:13:10.005** · Activity

- Considering scratch-scale reduction
- Designing B0 self-projection
- Tuning B0 projection scale

**00:13:27.590** · Activity

- Accounting for transformed inputs
- Selecting position-null axes
- Packing fixed eigenspaces

**00:13:39.565** · Activity

- Preparing Yp-based B1 detector
- Selecting lost-coordinate basis

**00:13:51.096** · Activity

- Preparing transformed covariance
- Testing round-19 basis

<details>
<summary>00:16:17.022 · Call 050 · submit_weights · Round 19</summary>

```json
{
  "request_id": "wiki-body-19",
  "reason": "Revert the common-token pointer to the round-17 role cache. Pack 128 informative token-embedding directions from the grammar scratch dimensions into quiet directions of the retained payload, and unpack that basis at final readout."
}
```

`source`

```python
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
def dual0(c,G,reg):
 A=np.linalg.inv(c+.012*np.eye(len(c)));A-=np.outer(A.sum(0),A.sum(0))/A.sum();g=G@A;z=g@G.T;g=np.linalg.solve(z+reg*np.diag(np.diag(z)),g);return g/np.sum(g*G,1)[:,None]
def dual(ix,c,G,reg=.1):
 o=np.zeros_like(G);o[:,ix]=dual0(c[np.ix_(ix,ix)],G[:,ix],reg);return o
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
roles='th ar dt po|of pp|to|cj|as rl|be bi|hv md|pr|n pl|nm|j|v|ed|ing|ly av nt|nu dg|co cn|cl|fr px|op|cp|nl lf eq|at da ap sp'.split('|');role={k:i for i,ss in enumerate(roles) for k in ss.split()};nr=len(roles);rp=rc+nr;en=rp+nr
for j,k in enumerate(kl):
 if k in role:
  a=rc+role[k];B(0,'mlp_out.weight')[a,j]=3/3.8;B(0,'mlp_out.weight')[a,j+N]=-3/3.8
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-48];S0=slice(10,en);AL=np.linalg.eigh(p[S0,S0]+1)[1][:,:-38];rd=128;L=AL@np.linalg.eigh(AL.T@(.83*C[S0,S0]+.17*cp[S0,S0])@AL)[1][:,-rd:];RR=A@np.linalg.eigh(A.T@C[ix]@A)[1][:,:rd];L=1.2*L;Xa=I[:,idx].copy();Xa[S0]=L@RR.T;zl=slice(2*N+nt,2*N+nt+rd);B(0,'mlp_in.weight')[zl,S0]=2*sd*L.T;B(0,'mlp_in.bias')[zl]=4;B(0,'mlp_out.weight')[en:,zl]=RR/2;B(0,'mlp_out.bias')[en:]=-2*RR.sum(1)
cx=Xa.T@C@Xa;px=Xa.T@p@Xa;A=np.linalg.eigh(px+np.ones_like(px))[1][:,:-46];cc=A.T@cx@A;c2=(Xa@A).T@cp@(Xa@A);a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@cx)*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx;q=B(1,'qkv.weight');out=B(1,'attn_out.weight')
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.2*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64);kk=k+384;q[kk:kk+64]=q[k:k+64];q[768+kk:832+kk]=q[768+k:832+k];q[1536+kk:1536+kk+nr,rc:rp]=sd*np.eye(nr);out[rp:en,kk:kk+nr]=np.eye(nr)/3
k=192;clk(q,k,2.1);q[1536+k:1536+k+32]=sd*X[:32];out[80:112,k:k+32]=3*np.eye(32)
for l,n,amp in [(4,.045,.72),(5,.35,.28)]:
 k=64*l;clk(q,k,n);q[1536+k:1536+k+nt,s:st]=sd*np.eye(nt);out[st:rc,k:k+nt]=amp*np.eye(nt)
D2=np.zeros((len(pd),768));D2[:,idx]=dual0(cx+px,Y[list(pd)]@Xa,.12);gate(1,D2,coef[N:],9,3.8,7.6)
rr='n cj:n pl 2|nm cj:nm 3|j cj:j 2.8|v cj:v 2.5|ed cj:ed 2.4|ing cj:ing 3|nu cj:nu 3|n co:cj n 1.3|nm co:nm cj 1.5|th j:n pl 1.7/co cl -1.3|th n:of be co 1.1|pp n:co cl 1|pr ed:th ar po 1.1|hv be:ing ed 1.5|to v:th ar po .9|md nt:v bi 1.8|hv nt:ed 2|be nt:j ed ar 1.3|pr av:be hv ed 1.7|th av:n j 1.6|cl nm:be ed nm 1.5|pp nu:co th cl .8|nm nm:be cl co .8|pp ar:n j 1|be ar:n j 1|ed pp:th po 1.2|n to:th ar 1.2|v to:v 1.3|ed to:v 1.3|pl as:th ar 1|nu n:pp co cl 1|ar ed:n 1.5|pr hv:ed 1.6|th nm:n nm 1.3';r=2*len(pd);mi=B(1,'mlp_in.weight');mb=B(1,'mlp_in.bias');mo=B(1,'mlp_out.weight')
for i,row in enumerate(rr.split('|')):
 aa,ts=row.split(':');a,d0=aa.split();ii=r+2*i;mi[ii:ii+2,rp+role[a]]=sd*2;mi[ii:ii+2,rc+role[d0]]=sd*2;mb[ii:ii+2]=[-8.5,-11.5];mo[gs:s,ii]=Gd@(vec(ts)@O);mo[gs:s,ii+1]=-mo[gs:s,ii]
q=B(2,'qkv.weight');qb=B(2,'qkv.bias');out=B(2,'attn_out.weight')
for l in range(12):
 k=64*l
 if l<4:q[k:k+64]=sd*1.68*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.05*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 else:
  clk(q,k,.056 if l<10 else .032)
  if l>=10:q[k+16:k+16+nr,rc:rp]=sd/3*3.2*np.eye(nr);q[784+k:784+k+nr,rp:en]=sd/3*3.2*np.eye(nr)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,12,.012,False),(512,256,c2,.46,.008,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 inds=off+np.arange(len(v));q[np.ix_(1536+inds,idx)]=sd*F.T;FO=F.copy()
 if top:qb[1536+inds]=-mu@Xa@F
 else:
  Z0=np.linalg.inv(cc+.013*np.eye(len(cc)))
  for n,beta in [(96,.14),(20,.2)]:
   H=Y[np.argsort(pr)[-n:]]@Xa@A;Z1=Z0@H.T;g0=H@Z1;FO-=beta*A@Z1@np.linalg.solve(g0+.08*np.diag(np.diag(g0)),H@Q)
 out[np.ix_(idx,inds)]=FO*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');w=len(Gd);mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=Gd.T/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];r=2*w;mi[r:r+nt,st:rc]=mi[r+nt:r+2*nt,st:rc]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain;r+=2*nt
for t in list(range(12,76))+list(range(80,112))+list(range(s,en)):
 mi[r,t]=sd;mb[r]=32;mo[t,r]=-1;B(2,'mlp_out.bias')[t]+=32;r+=1
mi[r:r+rd,idx]=sd*RR.T;mi[r+rd:r+2*rd,idx]=-sd*RR.T;mo[S0,r:r+rd]=L;mo[S0,r+rd:r+2*rd]=-L;b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>00:16:54.065 · Return 050 · submit_weights · Completed</summary>

```text
Wall time: 37.0343 seconds
Output:
```

```text
{"request_id":"wiki-body-19","round":19,"remaining":31,"training_unlocked_round":1,"status":"running"}
```

</details>

**00:17:03.172** · Activity

- Testing score

<details>
<summary>00:17:03.213 · Call 051 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-19"
}
```

</details>

<details>
<summary>00:24:35.167 · Return 051 · run_python · Completed</summary>

```text
Wall time: 451.9461 seconds
Output:
```

```text
{"request_id":"wiki-body-19","round":19,"remaining":31,"training_unlocked_round":1,"status":"completed","ppl":674.9093251402066}
```

</details>

**00:24:58.865** · Activity

- Evaluating grammar strength
- Testing topic scope
- Checking head variance

**00:25:14.460** · Activity

- Checking hash norm variation
- Planning hash scratch storage
- Designing MLP0 hash clipping

**00:25:23.963** · Activity

- Comparing normalization effects
- Implementing clipped normalization

**00:25:36.072** · Activity

- Testing covariance scaling
- Testing recency weighting

**00:25:39.993** · Activity

- Running final clipped score

<details>
<summary>00:28:06.691 · Call 052 · submit_weights · Round 20</summary>

```json
{
  "request_id": "wiki-body-20",
  "reason": "Try a bounded token identity code in the role-cache model: a fixed GELU clipping operation equalizes hash norms before previous-token transport and induction matching, without adding scratch dimensions."
}
```

`source`

```python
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
roles='th ar dt po|of pp|to|cj|as rl|be bi|hv md|pr|n pl|nm|j|v|ed|ing|ly av nt|nu dg|co cn|cl|fr px|op|cp|nl lf eq|at da ap sp'.split('|');role={k:i for i,ss in enumerate(roles) for k in ss.split()};nr=len(roles);rp=rc+nr;en=rp+nr
for j,k in enumerate(kl):
 if k in role:
  a=rc+role[k];B(0,'mlp_out.weight')[a,j]=3/3.8;B(0,'mlp_out.weight')[a,j+N]=-3/3.8
qp=B(0,'qkv.weight');bp=B(0,'qkv.bias');out=B(0,'attn_out.weight');pp=P-P.mean(1,keepdims=True)+m-m.mean();U=I-I.mean(0);v=np.linalg.solve(U@C@U+pp[1:].T@pp[1:]/1023+.00002*I,pp[0]);v-=v.mean();v/=v@pp[0];bp[0]=8;qp[768]=.38*6.5*v;qp[1536:1600]=.38*v;sg=np.array([1,-1]*4);ctr=np.repeat([.35,.45,.55,.65],2)
for j in range(8):bp[1536+8*j:1544+8*j]=-ctr[j]-np.linspace(-.04,.04,8);out[j,8*j:8*j+8]=sg[j]*850/8
B(0,'attn_out.bias')[:]=-m-P.mean(0);B(0,'attn_out.bias')[8:10]=[1024,-1024]
def clk(q,k,n):
 for j in range(8):
  r=k+2*j;q[r,8:10]=[-n,n];q[768+r,j]=sg[j];q[r+1,j]=sg[j]*n;q[768+r+1,8:10]=[1,-1]
idx=np.arange(en,768);ix=np.ix_(idx,idx);h=len(idx);A=np.linalg.eigh(p[ix]+np.ones((h,h)))[1][:,:-48];cc=A.T@C[ix]@A;c2=A.T@cp[ix]@A;a,e=np.linalg.eigh(cc);R=np.linalg.qr(rng.normal(size=(len(a),64)))[0];xx=((R.T/np.sqrt(a+.002))@e.T)@A.T;xx/=np.sqrt(np.sum((xx@C[ix])*xx,1))[:,None];X=np.zeros((64,768));X[:,idx]=xx
r=2*N+nt;F=np.linalg.solve(xx@xx.T,xx).T;mi=B(0,'mlp_in.weight');mo=B(0,'mlp_out.weight');mb=B(0,'mlp_in.bias');mi[r:r+64]=sd*4.5*X;mi[r+64:r+128]=-sd*4.5*X;mb[r:r+128]=-4.5;mo[en:,r:r+64]=-F/4.5;mo[en:,r+64:r+128]=F/4.5;X*=1.43
q=B(1,'qkv.weight');out=B(1,'attn_out.weight')
for l in range(3):
 k=64*l;clk(q,k,13);R=np.linalg.qr(rng.normal(size=(64,48)))[0].T@X;q[k+16:k+64]=sd*R;q[768+k+16:832+k]=-2.35*sd*R;q[1536+k:1600+k]=sd*X;out[12:76,k:k+64]=np.eye(64);kk=k+384;q[kk:kk+64]=q[k:k+64];q[768+kk:832+kk]=q[768+k:832+k];q[1536+kk:1536+kk+nr,rc:rp]=sd*np.eye(nr);out[rp:en,kk:kk+nr]=np.eye(nr)/3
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
 if l<4:q[k:k+64]=sd*1.86*X;q[768+k:832+k,12:76]=sd/3*np.eye(64)
 elif l<8:
  q[k:k+40]=sd*2.3*X[:40];q[768+k:808+k,12:52]=sd/3*np.eye(40);q[k+40:k+64,12:36]=sd/3*np.eye(24);q[808+k:832+k,80:104]=7*sd/3*np.eye(24);q[808+k:832+k]-=7*sd*.32*X[:24];q[808+k:832+k,12:36]-=7*sd*.22/3*np.eye(24)
 else:
  clk(q,k,.056 if l<10 else .032)
  if l>=10:q[k+16:k+16+nr,rc:rp]=sd/3*3.2*np.eye(nr);q[784+k:784+k+nr,rp:en]=sd/3*3.2*np.eye(nr)
for off,cnt,cv,g,reg,top in [(0,512,.87*cc+.13*c2,12,.012,False),(512,256,c2,.46,.008,True)]:
 z,Q=np.linalg.eigh(cv);Q=Q[:,-cnt:];F=A@Q;v=z[-cnt:];amp=g/(v+reg)
 if not top:amp/=np.sum(np.diag(Q.T@cc@Q)/(v+reg))
 inds=off+np.arange(len(v));q[np.ix_(1536+inds,idx)]=sd*F.T;FO=F.copy()
 if top:qb[1536+inds]=-mu[idx]@F
 else:
  Z0=np.linalg.inv(cc+.013*np.eye(len(cc)))
  for n,beta in [(96,.14),(20,.2)]:
   H=Y[np.argsort(pr)[-n:]][:,idx]@A;Z1=Z0@H.T;g0=H@Z1;FO-=beta*A@Z1@np.linalg.solve(g0+.08*np.diag(np.diag(g0)),H@Q)
 out[np.ix_(idx,inds)]=FO*(amp/gain)
mi=B(2,'mlp_in.weight');mb=B(2,'mlp_in.bias');mo=B(2,'mlp_out.weight');w=len(Gd);mi[:w,gs:s]=sd/3*np.eye(w);mi[w:2*w,gs:s]=-sd/3*np.eye(w);mo[:,:w]=Gd.T/gain;mo[gs:s,:w]-=3*np.eye(w);mo[:,w:2*w]=-mo[:,:w];r=2*w;mi[r:r+nt,st:rc]=mi[r+nt:r+2*nt,st:rc]=sd*1.25*np.eye(nt);mb[r:r+nt]=-.90;mb[r+nt:r+2*nt]=-4.;mo[:,r:r+nt]=Z.T/gain;mo[:,r+nt:r+2*nt]=-Z.T/gain;r+=2*nt
for t in list(range(12,76))+list(range(80,112))+list(range(s,en)):
 mi[r,t]=sd;mi[r+1,t]=-sd;mo[t,r]=-1;mo[t,r+1]=1;r+=2
b['ln_f.weight'][10:]=sd*gain;save_body(b,'body.f32')
```

</details>

<details>
<summary>00:28:37.297 · Return 052 · submit_weights · Completed</summary>

```text
Wall time: 30.5960 seconds
Output:
```

```text
{"request_id":"wiki-body-20","round":20,"remaining":30,"training_unlocked_round":1,"status":"running"}
```

</details>

<details>
<summary>00:28:43.013 · Call 053 · run_python · progress</summary>

```json
{
  "mode": "progress",
  "request_id": "wiki-body-20"
}
```

</details>

<details>
<summary>00:36:23.011 · Return 053 · run_python · Completed</summary>

```text
Wall time: 459.9857 seconds
Output:
```

```text
{"request_id":"wiki-body-20","round":20,"remaining":30,"training_unlocked_round":1,"status":"completed","ppl":635.1836615412792}
```

</details>

**00:36:41.803** · Activity

- Considering clipped topic readout
- Evaluating clipped attention
- Testing null-gate correction

**00:37:00.203** · Activity

- Evaluating anti-self projections
- Planning offset-aware heads
- Estimating spare capacity

**00:37:14.041** · Activity

- Designing a conditioned cache
- Defining grammar-conditioned states

**00:37:31.385** · Activity

- Refining grammar-topic weights
- Calibrating logit temperature
- Assessing prior sharpness

**00:37:41.060** · Activity

- Applying holistic shrink
- Concluding the evaluation

<details>
<summary>00:37:41.072 · Call 054 · finish_experiment</summary>

```json
{
  "round": 20
}
```

</details>

<details>
<summary>00:37:41.605 · Return 054 · finish_experiment · Completed</summary>

```text
Wall time: 0.5252 seconds
Output:
```

```text
{"sealed":true,"selected_round":20}
```

</details>

<a id="reply-1"></a>

### 00:37:50.354 · Final response

Sealed **round 20** with a full-training-set perplexity of **635.18**, the lowest of the 20 candidates evaluated. I used **20 of 50** forward evaluations. The held-out test score was not returned to me.

The selected body combines a fixed word-frequency prior, hand-written grammar and phrase rules, topic cues pooled over the passage, and attention that retrieves what followed similar earlier contexts. The final improvement came from clipping the token features used for matching, so that a large embedding norm alone could not produce a strong match. This lowered training perplexity from the previous best of **674.91** to **635.18**.
