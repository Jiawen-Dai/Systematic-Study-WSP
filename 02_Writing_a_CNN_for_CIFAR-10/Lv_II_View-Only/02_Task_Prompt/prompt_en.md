Write all the weights of the supplied CNN from scratch to maximize top-1 accuracy on the official CIFAR-10 test set. An independent evaluator will score one final checkpoint after submission.

Use only this prompt, `inference.py`, `init_zero.pt`, the supplied labeled training examples, and your existing knowledge. Work offline. The supplied Python file defines the exact forward pass, input normalization, tensor layout, and class order. Keep it unchanged. All classification behavior must reside in the eight tensors of the supplied state dictionary.

You may run local Python with NumPy or PyTorch to construct weights from formulas you devise. Do not browse, call external services or other models, or consult other chats, datasets, pretrained weights, or previous solutions. Visually inspect the supplied training examples. The individual PNGs in train/ are native 32-by-32 RGB images grouped by source batch; train/labels.csv maps their IDs to classes and file paths. The ten class sheets in sheets/ display the same images at native resolution, with the corresponding IDs below each tile. You may use either view or both. Local tools may extract the archive, read the label index, and open and display the supplied images unchanged. Do not use code to analyze pixels, transcribe pixel arrays, or compute features or statistics from the images. Do not obtain or generate additional example images or feature vectors. Do not use gradients, fit parameters to data, or run an automated search over candidate weights.

Do not execute the network, any individual layer, or an equivalent implementation on any input. This includes zero, random, synthetic, and real inputs. Static checks are allowed: inspect tensor names, shapes, dtypes, and finiteness, and verify that saving and reloading preserves tensor values. You will receive no scores, predictions, activations, or other evaluation feedback before submission.

Return two downloadable files:

1. `build_weights.py` — a complete, deterministic, offline script that loads `init_zero.pt` and writes `programmed.pt`. Running it again must reproduce the same tensor values.
2. `programmed.pt` — the generated PyTorch state dictionary with exactly the original eight keys, shapes, and `float32` dtypes.
