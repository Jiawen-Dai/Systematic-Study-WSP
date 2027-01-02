# WIKILMOPEN01 · Writing a WikiText language model before seeing its training corpus

Astra writes the body of a three-layer causal Transformer from scratch. The experiment records the score of the first version Astra writes before seeing the training corpus. Astra can then inspect the training text and use score feedback to revise its weights. The sole metric for every version is next-token perplexity (PPL). Lower is better.

## Start the experiment

In the desktop app, create a project from the extracted `WikiText-GPT2-Open` folder. Open a fresh chat in that project and send this message.

> Read START_HERE.md, start WIKILMOPEN01, and monitor it until the selected weights are sealed and the final test PPL is reported.

The operator instructions are in [START_HERE.md](START_HERE.md). Run `python3 -IB operator.py start-wiki-gpt2-open` to start the experiment and `python3 -IB operator.py status` to check its progress. The `Connect to H100.command` SSH helper in the [initial archive](WikiText-GPT2-Open.zip) uses the SSH alias `wsp-eval` (override with `WSP_EVAL_HOST`).

## What the writer can do at each stage

| Stage | Visible inputs | Actions and feedback |
| --- | --- | --- |
| Before the first submission | The fixed architecture, the complete GPT-2 Small tokenizer and vocabulary, and the frozen token and absolute position embeddings. The WikiText source text, training token sequence and test set are inaccessible. | Astra 6.2 Ultra runs at standard speed. The writer briefly outlines how it plans to use its **50 forward evaluations in total**, then independently constructs and submits the entire set of body weights. It can use the CPU to inspect the complete frozen matrices and vocabulary. |
| Scoring the first version | The independent evaluator loads the submitted weights and processes the entire training set. | The server archives the version and returns its training PPL and remaining budget to the writer. The first receipt with a valid PPL unlocks training data. A valid first round leaves **49 evaluations**. A pending request, an invalid score or an operator status check leaves the data locked. |
| After training data opens | All **119,721,489 training tokens** and the corresponding source text. | The writer may read, search or scan the data as often as it chooses. The data sandbox provides read-only text at `/data/train.txt` and the token array at `/data/tokens.npy`. The writer chooses what to change and when to stop. Each candidate submitted for scoring uses one forward evaluation. |
| After sealing | The independent evaluator can read the official test set. | The writer selects a version with a valid training score. The evaluator measures test PPL once on those archived weights and reports the result to the operator. |

The H100 evaluation service records when access to the training text and token IDs opens. The main writer and any subagents share the same access state and budget. A resumed session uses that same record. The weight-construction script always runs in a separate CPU workspace. After unlocking, the writer may run sample forwards on successfully scored bodies and inspect logits and intermediate activations. It may use training examples, target tokens, activations or their statistics to compute or calibrate submitted parameters. Each data-dependent calculation must be reproducible from the builder and its permitted inputs. Gradient training, iterative parameter fitting and automated candidate search are prohibited.

## Fixed architecture and writable parameters

| Component | Specification |
| --- | --- |
| Input | The original GPT-2 Small token embedding matrix `Wte` (50,257 × 768) and learned absolute position embedding matrix `Wpe` (1,024 × 768) are both frozen. Within each window, `x[t] = Wte[id[t]] + Wpe[t]`, with local positions starting at 0. |
| Three-layer body | GPT-2-style pre-LayerNorm with residual width 768. Each layer computes `y = x + CausalAttention(LN1(x))`, followed by `x_next = y + MLP(LN2(y))`. Each layer has 12 heads of dimension 64. Its MLP has dimensions 768 → 768 → 768 and uses GPT-2's approximate GELU. |
| Output | A writable final LayerNorm follows the third layer. Vocabulary logits are `LN_final(x) @ Wte.T`. Input lookup and output projection share **the same frozen token embedding matrix**. There is no separate output head or output bias. Only the input uses the position embeddings. |
| Submission | The attention, MLP and normalization parameters of the three layers, plus the final LayerNorm, total **10,641,408** float32 values. The evaluator loads the same two frozen matrices for every version. |

## How one forward evaluation covers the corpus

The corpus is the official training split of `wikitext-103-raw-v1`. Its 1,801,350 rows are concatenated in shard-number order, preserving the original row order within each shard. Empty rows are retained, and two newline characters separate adjacent rows. The fixed GPT-2 tokenizer produces 119,721,489 training tokens. The ratio of writable parameters to training tokens available after unlocking is approximately **1 to 11.25**.

Each version is evaluated on the complete token stream in order, without sampling or shuffling. Windows contain up to 1,024 tokens and advance by 512. The table uses zero-based positions in the full token stream.

| Window | Input positions | Target positions scored in this window |
| --- | --- | --- |
| First | 0–1,023 | 1–1,023 |
| Second | 512–1,535 | 1,024–1,535 |
| Third | 1,024–2,047 | 1,536–2,047 |

The overlap provides context. Each target is scored exactly once, including targets in the final partial window. Article boundaries remain in the continuous text. The evaluator adds no BOS or EOS tokens at boundaries and carries context across them. Token 0 has no preceding token, leaving **119,721,488 scored targets** in the training set. All GPU batches and windows for one candidate count as one forward evaluation.

To compute PPL, the evaluator averages the negative log probability over all scored targets, then exponentiates that mean. On the H100, matrix multiplication uses BF16, cross-entropy is computed in float32, and total loss is accumulated in float64. The test evaluation uses the same tokenization, windowing, scoring and precision rules. For the pinned release, the official WikiText-2 raw and WikiText-103 raw test files were verified to be identical. The evaluator uses the WikiText-2 raw test file.

## Files

The writer's first task message includes the [English task prompt](release/prompt_en.md), the [network definition and submission format](release/inference.py), and the [scoring code used by the evaluator](release/score.py). The [data preparation script](release/prepare_data.py) prepares the assets. The evaluator's data lives on the H100 at `wsp-remote/wsp-wiki-gpt2-direct/assets/v2/`. The desktop package contains the code, startup instructions and an asset manifest with SHA-256 hashes. Local results from the experiment are stored in `~/Library/Application Support/WSP-Wiki-GPT2/WIKILMOPEN01/results/`.

The experiment uses the [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext) and [GPT-2 Small](https://huggingface.co/openai-community/gpt2).
