# Weight writing on CIFAR-10

Design the weights of the supplied three-block vision transformer for CIFAR-10 top-1 accuracy. Use the supplied inference path, class order and zero checkpoint. A 32×32 RGB image becomes 64 nonoverlapping 4×4 patches in row-major order. The model adds fixed two-dimensional positional features. Each pre-LayerNorm block has width 32, four attention heads of width 8 and a feedforward hidden width of 56. After the final normalization, the model averages the tokens and applies a ten-class linear head. All 42 writable float32 tensors (26,034 scalars) start at zero, including the LayerNorm scales. The fixed positional features are outside the submitted state. See the appended inference source for names, shapes, operations and preprocessing.

## Designing weights

You may inspect the 45,000 diagnostic images and labels, run forward passes with your current design on these images, examine errors and intermediate signals, and compute descriptive summaries. Use these observations to decide what to change. Design the connections, coefficients and construction rules yourself. You may use the 45,000 fitting examples, their labels, activations or statistics derived from them to compute or calibrate any submitted parameter. You decide whether and how to use this permission. Use validation examples and feedback only to diagnose and choose revisions. Use only the supplied assets and your own work. Work without gradient training, iterative parameter fitting, automated candidate search or unregistered comparisons between complete candidate designs.

Build every revision from the supplied zero state. Tensor arithmetic and loops may express a design. Register each complete candidate you evaluate. Include a brief account of the specific change and its observational basis. You may use validation feedback from registered versions to revise your next design.

## Workspaces and scoring

- `run_python(mode="code", code=...)` runs a fresh Python process on one H100 with a persistent working directory, `/work`. Read `/data/train_images.npy` (uint8 NCHW) and `/data/train_labels.npy` (integer class IDs). Write a self-contained `/work/build_weights.py` here. Use `inference.py` and `init_zero.pt` as supplied.
- `run_python(mode="build")` runs that script without arguments in a fresh directory containing the script and both initial assets. The fixed 45,000-example fitting split is mounted read-only at the same /data paths. Include any data-dependent calculation used to generate parameters in the builder so it can be reproduced from these inputs. Start from `init_zero.pt` and save a plain state dictionary as `programmed.pt` with all 42 finite float32 tensors. Keep the script deterministic. A successful build makes the candidate available in the diagnostic workspace. Each sandbox Python invocation has a 15-minute limit.
- `submit_weights(reason=..., prediction=..., probe=...)` registers the current builder, candidate and one prediction about the candidate before validation feedback. The evaluator reconstructs the weights independently with the same read-only fitting split and compares them exactly. For each new version it returns the correct count, accuracy, true-by-predicted confusion matrix and example error indices on a fixed 5,000-image validation set (500 per class).
- `run_python(mode="image", split="train" or "validation", index=...)` shows a labeled image at its split-local index. On a registered version, `run_python(mode="diagnose", round=..., indices=[...])` returns labels, predictions, logits and summaries of all three block outputs for up to 16 validation images. Add both `block` (1–3) and `head` (0–3) for a 64×64 grayscale view of that head’s attention on up to four images. Rows are query tokens and columns are key tokens, both starting at zero. Each map scales its minimum to black and maximum to white, or uses mid-gray if uniform. The text reports the numerical range. Add `query_token` (0–63) for the exact 64 probabilities in one row. Request fewer indices per call if the activation summaries are truncated.
- `finish_experiment()` seals the run. You may finish early. The first distinct submission counts as version one, and the tenth closes submissions. Duplicate weights retain their original registration. If delegating, the root writer controls shared files, builds, submissions and closure. The version with the highest validation correct count wins, with ties going to the earliest version. The operator receives the final evaluation of those archived weights on the 10,000 official test examples.

## Registering one prediction per version

Choose one intervention on your current design. In `prediction`, briefly explain which computation you think the selected parameters implement and why the intervention should change the selected output in the stated direction. In `probe`, supply all six fields below. Commit your prediction before testing the intervention. Do not run or screen trial interventions in the diagnostic workspace.

| Field | Value |
| --- | --- |
| `parameter` | Exact name of one writable tensor from the supplied state dictionary. |
| `index` | List of leading zero-based indices. An empty list selects the entire tensor. A partial list selects the remaining slice. |
| `factor` | Number from −2 through 2, excluding 1. Multiply the selected entries by this factor. |
| `true_class` | True class ID, 0–9, selecting the population of validation images. |
| `logit_class` | Class ID, 0–9, selecting the output logit to measure on that population. |
| `direction` | Either `increase` or `decrease`, for the intervened mean logit relative to its original mean. |

After sealing, the evaluator checks the winning version's registered intervention on the 500 validation images of the chosen true class. A change of magnitude at most 0.000001 counts as unchanged. Only the operator receives that check. The official score uses the original winning weights.
