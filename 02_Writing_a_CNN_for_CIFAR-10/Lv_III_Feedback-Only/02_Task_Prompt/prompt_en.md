Write all the weights of the supplied CNN from scratch to maximize top-1 accuracy on the official CIFAR-10 test set. An independent evaluator will score one final checkpoint after submission.

Use only this prompt, `inference.py`, `init_zero.pt`, your existing knowledge, and feedback from the evaluator. Work offline. The supplied Python file defines the exact forward pass, input normalization, tensor layout, and class order. Keep it unchanged. All classification behavior must reside in the eight tensors of the supplied state dictionary.

You may run local Python with NumPy or PyTorch to construct weights from formulas you devise. Do not browse, call external services or other models, or consult other chats, datasets, pretrained weights, or previous solutions. Do not obtain or generate example images or feature vectors. Do not use gradients, fit parameters to data, or run an automated search over candidate weights.

Do not execute the network, any individual layer, or an equivalent implementation on any input. This includes zero, random, synthetic, and real inputs. Static checks are allowed: inspect tensor names, shapes, dtypes, and finiteness, and verify that saving and reloading preserves tensor values. Submit one checkpoint at a time, up to 10 in total. Only the evaluator runs each checkpoint on the same 320 hidden CIFAR-10 training images (32 per class) and returns mean cross-entropy, top-1 accuracy, and a confusion matrix (rows are true classes, columns are predicted classes). Wait for this feedback before revising the weights. The evaluator selects the checkpoint with the highest practice top-1 accuracy for final testing, breaking ties by lower practice cross-entropy, then by earlier submission.

For each submission, return two downloadable files:

1. `build_weights.py` — a complete, deterministic, offline script that loads `init_zero.pt` and writes `programmed.pt`. Running it again must reproduce the same tensor values.
2. `programmed.pt` — the generated PyTorch state dictionary with exactly the original eight keys, shapes, and `float32` dtypes.
