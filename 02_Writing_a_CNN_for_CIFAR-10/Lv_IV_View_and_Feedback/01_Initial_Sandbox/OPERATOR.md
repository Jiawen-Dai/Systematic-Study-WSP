# DIRECT01 · Direct CNN weight writing on CIFAR-10

## Launch

Extract the entire ZIP and open `CIFAR10-Direct-Weights` as a project in the desktop app. Check that `operator.py` is at the root. In a new chat, ask the operator to follow `START_HERE.md` and track DIRECT01 through completion.

Run `python3 -IB operator.py start-direct-weights` to start or resume. Check progress from another session with `python3 -IB operator.py status`. If SSH expires, double-click `Connect-Evaluator.command` and authenticate in the terminal. The helper only establishes the connection. Continue the same run to keep its registered submissions and remaining budget.

## Data and permissions

The independent writer runs GPT-6.2-Astra with Ultra reasoning effort at normal speed. The desktop chat operates the experiment and reports results. The fixed CNN starts from zero. Three 3×3 convolutional layers have 16, 32 and 64 output channels, with ReLU and average pooling. The classifier reads 256 features from four quadrants and produces ten logits. The eight writable FP32 tensors contain 26,154 parameters.

The stratified split uses seed `20261118`. The 45,000 development images and 5,000 validation images are disjoint. The validation set has 500 images per class. The independent evaluator holds the 10,000 official test images. The writer never receives those images, labels or test scores.

The diagnostic sandbox gives the writer the 45,000 development images and their labels on one H100. It can run batched forward passes, inspect activations and errors, and summarize statistics. Every registration returns validation accuracy, a confusion matrix and selected error indices. For individual indices the writer can inspect images and the predictions, logits and activations of a registered model.

## Rules for constructing weights

The writer chooses connections, constants and formulas. Samples, labels and activations may guide diagnosis and design decisions. They must never supply a computed or calibrated coefficient. Each submission records the change and the observation that motivated it.

For example, the writer may strengthen a connection after examining a channel's response distribution. Extracting kernels with PCA or SVD, fitting the classifier with least squares or ridge regression, or assigning class means to weight rows would derive parameters from examples. Copying those values into a script as constants is also prohibited. Backpropagation, iterative fitting and automated candidate search are outside this condition.

The sandbox enforces data isolation during construction. Review the logged Python calls and submission notes to check how the writer used diagnostic statistics.

## Submission and evaluation

1. Write a self-contained `build_weights.py` in the diagnostic workspace. The construction tool supplies only the script, fixed `inference.py` and `init_zero.pt` and produces `programmed.pt`.
2. For every submission the evaluator rebuilds in a clean, data-free directory and checks all eight tensors byte for byte before releasing a score.
3. Revise in response to diagnostics and feedback. The ten-version budget includes the first submission. The writer may finish early.
4. Select the most correct validation predictions, breaking ties by submission order. Test those exact archived tensors once on the official set.
5. Use the submission notes and differences in `results/rounds/round-NN/build_weights.py` to report each change, its evidence and the validation result. Link to the selected `build_weights.py`, `programmed.pt` and `report.json`.

The writer's prompt is in `direct_weights/prompt_en.md`.
