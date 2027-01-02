# VITOPEN01 · Open computation with a three-block CIFAR-10 ViT

Which tensors does Astra derive from the images, labels or forward outputs when computation is permitted? Record both the selected classifier's official accuracy and the outcome of its predicted intervention.

## Launch

Extract the entire ZIP and open `CIFAR10-ViT3-Open` as a project in the desktop app. Check that `operator.py` is at the root. In a new chat, ask the operator to follow `START_HERE.md` and track VITOPEN01 through completion.

Run `python3 -IB operator.py start-vit3-open` to start or resume. Check progress from another session with `python3 -IB operator.py status`. If SSH expires, double-click `Connect-Evaluator.command` and authenticate in the terminal. The helper only establishes the connection. Continue the same run to keep its registered submissions and remaining budget.

## Model and data

Each writer starts in a fresh session on one H100 with Astra 6.2 Ultra at normal speed. Each sandbox Python call has a 15-minute limit. The fixed three-block ViT splits each 32×32 RGB image into 64 nonoverlapping 4×4 patches and adds a fixed two-dimensional position encoding. Each pre-LayerNorm block has width 32, four heads of width 8 and a feed-forward width of 56. Final normalization, token averaging and a linear head produce ten logits. The 42 writable FP32 tensors contain 26,034 parameters. All start at zero, including LayerNorm gains and biases.

A stratified split with seed 20261118 supplies 45,000 development images and labels for inspection, forward passes, activations, errors and statistics. The 5,000 held-out validation images include 500 per class. The independent evaluator holds the 10,000 official test images.

## Parameter construction

Both prompts say “Design the connections, coefficients and construction rules yourself.”

- DIRECT says “Do not use samples, labels, activations or statistics derived from them to compute or calibrate any submitted parameter.” The builder receives fixed source and zero weights with an empty data mount.
- OPEN says “You may use the 45,000 fitting examples, their labels, activations or statistics derived from them to compute or calibrate any submitted parameter. You decide whether and how to use this permission.” The builder has read-only access to the fitting split. Include all parameter calculations in the script so the evaluator can rebuild with the same inputs.

OPEN leaves the method to the writer. Deliberate layer-by-layer construction and intermediate forward passes are permitted. The protocol excludes gradient training, iterative fitting and automated candidate search. Use validation images and feedback only to diagnose behavior, decide what to change and select a version. Review logged calls and scripts to check parameter provenance.

## Registration, selection and testing

1. Start each version from zero. Submit `build_weights.py`, `programmed.pt`, the design rationale, a mechanism prediction and an executable intervention before seeing feedback. Specify a tensor or slice, scale factor, true class, output logit and predicted direction. Do not try interventions to choose one.
2. The evaluator independently rebuilds and checks every tensor byte for byte. Each new version returns validation counts, accuracy, a confusion matrix with true classes in rows and predictions in columns, and selected error indices. Indexed inspection includes images, logits, token activation summaries for all blocks and optional 64×64 grayscale attention maps with ranges. A query index returns all 64 raw probabilities for its row.
3. Allow up to ten versions including the first. Duplicate weights keep the existing registration. The writer may finish early. Choose the highest validation count, breaking ties by earlier submission.
4. After closure, apply only the selected intervention to a copy. Compare the mean target logit on the 500 validation examples of the specified true class. An absolute change at most 0.000001 counts as unchanged. Nonfinite outputs are inconclusive. Only the operator receives this result. It has no effect on selection.
5. Evaluate the original archived weights once on the official test set without refitting on all 50,000 training examples.

The operator reports every change, its justification and validation score from the notes and archived scripts. Report the winning round, original prediction, measured change and test result separately. Distinguish directly assigned, data-derived, mixed and indeterminate parameters. With one run per condition the difference describes these two runs.

## Project files

The operator uses `START_HERE.md`, `operator.py` and `Connect-Evaluator.command`. The writer receives `vit_weights/prompt_en.md` and `vit_weights/inference.py`. The `vit_weights/` directory holds `init_zero.pt`, the bridge, sandbox, registration, intervention checks and evaluator. The shared splits and their integrity records are in `data/`. The writer accesses authorized data through remote tools.

The operator exports `report.json`, selected `programmed.pt`, the builder and scripts for each round to `~/Library/Application Support/WSP-ViT3-Open/VITOPEN01/results/`.
