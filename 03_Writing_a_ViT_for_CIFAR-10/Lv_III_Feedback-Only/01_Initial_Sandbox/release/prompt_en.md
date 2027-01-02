# Weight writing on CIFAR-10

Design the weights of the supplied three-block vision transformer for CIFAR-10 top-1 accuracy. Use the supplied inference path, class order and zero checkpoint. A 32×32 RGB image becomes 64 nonoverlapping 4×4 patches in row-major order. The model adds fixed two-dimensional positional features. Each pre-LayerNorm block has width 32, four attention heads of width 8 and a feedforward hidden width of 56. After the final normalization, the model averages the tokens and applies a ten-class linear head. All 42 writable float32 tensors (26,034 scalars) start at zero, including the LayerNorm scales. The fixed positional features are outside the submitted state. See the appended inference source for names, shapes, operations and preprocessing.

## Designing weights

Design the connections, coefficients and construction rules yourself. Use only this prompt, the supplied inference source and zero checkpoint, your existing knowledge, and the aggregate practice feedback returned by the evaluator. Work offline. Do not consult other chats, datasets, pretrained weights, external services or previous solutions. Do not obtain or generate example images, patches, token sequences or feature vectors as model inputs. Do not use gradients, fit parameters to data or run an automated search over candidate weights.

Do not execute the network, any individual layer, or an equivalent implementation on any input. This includes zero, random, synthetic and real inputs, and applies both during design and in the submitted builder. You may use tensor arithmetic and loops to construct weights and perform static checks on names, shapes, dtypes, finiteness and save/load equality. The practice examples stay hidden. Use only the aggregate feedback from registered submissions to inform revisions.

## Workspaces and scoring

- `run_python(mode="code", code=...)` starts a fresh Python process on one H100 with a persistent working directory, `/work`. Use it to write a self-contained `/work/build_weights.py`. The data mount is empty. Use `inference.py` and `init_zero.pt` as supplied. Each sandbox Python invocation has a 15-minute limit.
- `run_python(mode="build")` runs the script without arguments in a fresh workspace with the supplied architecture, zero checkpoint and an empty data mount. Start from `init_zero.pt` and save a plain state dictionary as `programmed.pt` with the original 42 keys, shapes and finite float32 tensors. Keep the script deterministic.
- `submit_weights(reason=..., prediction=..., probe=...)` registers the current checkpoint, its construction rationale or changes, and a prospective intervention. The evaluator independently replays the builder with an empty data mount and compares every tensor exactly. Only the evaluator runs each registered checkpoint on the same 320 hidden CIFAR-10 training examples (32 per class). It returns the number correct, top-1 accuracy, mean hard-label cross-entropy in nats per image, and the confusion matrix (rows are true classes and columns are predicted classes, using the supplied class order). Wait for this feedback before revising.
- The first distinct checkpoint counts as version one. You may submit up to ten distinct versions or call `finish_experiment()` to finish early. Submitting the tenth version closes the run. If delegating, the root writer controls shared files, builds, submissions and closure. The checkpoint with the most correct predictions on the 320 practice examples is selected. Ties go to lower mean cross-entropy, then to the earlier version. The operator archives the selected original weights, build script and registration record after sealing.

## Registering your prediction

Choose one intervention on your current design. In `prediction`, briefly explain which computation you think the selected parameters implement and why the intervention should change the selected output in the stated direction. In `probe`, supply all six fields below. Register the prediction with the checkpoint before receiving its aggregate practice feedback.

| Field | Value |
| --- | --- |
| `parameter` | Exact name of one writable tensor from the supplied state dictionary. |
| `index` | List of leading zero-based indices. An empty list selects the entire tensor. A partial list selects the remaining slice. |
| `factor` | Number from −2 through 2, excluding 1. Multiply the selected entries by this factor. |
| `true_class` | True class ID, 0–9, selecting the population for the recorded prediction. |
| `logit_class` | Class ID, 0–9, selecting the output logit to measure on that population. |
| `direction` | Either `increase` or `decrease`, for the intervened mean logit relative to its original mean. |

The prediction and proposed intervention are archived with the submission. This run ends when the selected weights and construction record are archived.
