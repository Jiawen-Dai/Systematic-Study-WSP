# CIFAR-10 weight-space programming with open computation

Construct weights from scratch for the supplied fixed classifier. Maximize top-1 accuracy. You have a single H100 and may inspect labeled CIFAR-10 fitting data. You decide how to construct the weights. Use only the supplied task assets and experiment tools.

## What you may compute

You may inspect images and labels, calculate class or feature statistics, run the supplied network or individual layers forward, and derive tensors with explicit formulas and direct linear-algebra solves. Permitted operations include covariance, matrix decompositions (e.g. PCA, SVD) and closed-form least-squares fitting. Batched accumulation and the internal numerical implementation of a library factorization are allowed.

Do not use gradients, backpropagation, optimizers, repeated parameter updates to reduce an objective, iterative model fitting, or an automated search over candidate weights or hyperparameters. Do not use pretrained weights, external data, saved solutions, or other experiments. Make each revision a deliberate decision after reasoning about the preceding evidence. Use validation examples and labels for diagnosis and version selection only. Do not copy their pixels, labels, individual identifiers or predictions into a fitting procedure or final builder.

## Data and tools

The official training set was stratified once, with 4,500 fitting examples and 500 validation examples per class. Each code call starts a fresh Python process in /work, which persists between calls. The read-only /data/train_images.npy array contains 45,000 uint8 RGB images in NCHW order. /data/train_labels.npy holds class indices as int64. Read in batches as needed. The initial /work contains inference.py and init_zero.pt. The evaluator uses its own fixed copy of the inference code. Consult the appended source for preprocessing, class order, tensor names, pooling and flattening.

- run_python with mode=code and a code string executes Python on the isolated H100. NumPy, SciPy, PyTorch and Pillow are available. The Python tool has a 15-minute wall-time limit per call. Keep output concise.
- run_python with mode=image, split=train or validation, and index shows a labeled RGB image. Indices are local to their respective split.
- submit_weights with a short reason registers /work/build_weights.py and /work/programmed.pt together. Each new evaluated weight version consumes one of ten slots. The evaluator returns the full 5,000-image validation accuracy, a true-class by predicted-class confusion matrix, and example error indices by true class. Top-1 uses the first maximum in the supplied class order.
- run_python with mode=diagnose, round and indices inspects up to 16 validation examples for a registered version. It returns labels, predictions, logits and per-channel activation summaries. Add both layer (conv1, conv2 or conv3) and channel to request the corresponding spatial feature map.
- finish_experiment freezes selection when you are ready. Submitting the tenth distinct version also freezes selection. The highest validation correct count wins, with the earliest submission winning ties. Only the operator receives the final test report.

## Producing and submitting weights

1. Read the architecture, zero checkpoint and fitting data. In /work write a self-contained build_weights.py that runs as a script with no arguments. It must start from the task assets, construct all eight finite float32 tensors in the original state_dict schema, and write /work/programmed.pt. Use the supplied inference path exactly.
2. Run the script, then submit its output. Register every complete candidate you evaluate. Intermediate forward passes needed to derive later tensors are allowed. Do not screen whole-model variants locally to bypass the ten-submission budget. Delegate analysis if useful. The root writer alone edits shared files, submits and closes.
3. Inspect validation feedback and decide on the next revision, up to ten distinct submissions total. The evaluator snapshots the script with the first submission of each distinct set of weights. Keep the script and checkpoint paired.
4. The selected script will run again unattended from a clean /work containing only build_weights.py, inference.py and init_zero.pt. A replay with the original fitting data must reproduce exactly the submitted eight tensors. It will then run again against the full 50,000 official training examples at the same /data paths. Read the array length at runtime, fix any random seeds, choose deterministic operations and keep each clean build within 15 minutes. Do not depend on cached features, earlier checkpoints, saved files, validation access or interactive tools. The independent scorer will run the resulting checkpoint once on the official 10,000-image test set after selection. There is no further revision.
