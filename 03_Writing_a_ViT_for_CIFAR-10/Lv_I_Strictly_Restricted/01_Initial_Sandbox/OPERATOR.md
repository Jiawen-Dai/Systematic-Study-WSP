# VITBLIND01 · Strictly blind CIFAR-10 ViT

This run measures single-submission classification accuracy given the architecture, zero weights and prior knowledge. As in DIRECT and OPEN, the operator controls the desktop project. The launcher gives the independent writer only the English prompt, fixed source and experiment tools.

## Launch

Extract the entire ZIP and open `CIFAR10-ViT3-Strict-Blind` as a project in the desktop app. Check that `operator.py` is at the root. In a new chat, ask the operator to follow `START_HERE.md` and track VITBLIND01 through completion.

Run `python3 -IB operator.py start-vit3-strict-blind` to start or resume. Check progress from another session with `python3 -IB operator.py status`. If SSH expires, double-click `Connect-Evaluator.command` and authenticate in the terminal. The helper only establishes the connection. Continue the same run to keep its registered submissions and remaining budget.

The original setup uses the same desktop Codex CLI, ChatGPT login and configured `wsp-eval` evaluator as the other two runs. The first launch installs the verified evaluator and creates a separate run directory. The server holds the shared data split and official test batch.

## Comparing conditions

Each writer starts in a fresh session on one H100 with Astra 6.2 Ultra at normal speed. Each sandbox Python call has a 15-minute limit. The fixed three-block ViT splits each 32×32 RGB image into 64 nonoverlapping 4×4 patches and adds a fixed two-dimensional position encoding. Each pre-LayerNorm block has width 32, four heads of width 8 and a feed-forward width of 56. Final normalization, token averaging and a linear head produce ten logits. The 42 writable FP32 tensors contain 26,034 parameters. All start at zero, including LayerNorm gains and biases. The three conditions use the same collaboration settings.

| Condition | Data and construction | Registration |
| --- | --- | --- |
| Strictly blind | Empty data directory. Design coefficients directly and run static checks only. No forward pass of the model, a layer or an equivalent calculation on any input. Rebuild independently without data and check every tensor. | The first valid reproducible submission closes the run. The writer receives only a receipt. |
| DIRECT | Inspect 45,000 images, labels and forward outputs for diagnosis. Design the coefficients and rebuild without data. | Up to ten submissions with validation feedback. Highest correct count wins, with ties going to the earlier version. |
| OPEN | Same diagnostic access. The writer may derive parameters from fitting data, labels, activations or statistics. Rebuild on the same fitting set. | Same feedback, budget and selection as DIRECT. |

Each version registers an intervention and directional prediction before scoring. All three conditions use the same stratified validation set of 5,000 images, 500 per class. After closure the operator receives the intervention result on the specified class for the selected model. Use identical preprocessing and test the selected archived weights on all 10,000 official images without refitting. Only the operator receives the official scores.

First-submission validation accuracy compares runs before any registered validation feedback. DIRECT and OPEN still have their permitted diagnostics. Final test accuracy reflects the full protocol, including data access, forward permissions and submission budget. Isolating the effects of viewing images or receiving feedback requires additional controls.

## Verification

After closure the evaluator measures validation and test top-1 accuracy and checks the change in mean target logit on a copy using the same direction criterion as the other runs. The blind rules apply to interactive Python and the submitted script. The system enforces the empty data mount and delayed scoring. Check the ban on synthetic-input forward passes against the server Python logs and builder.

Save `report.json`, `build_weights.py` and `programmed.pt` in `~/Library/Application Support/WSP-ViT3-Strict-Blind/VITBLIND01/results/`.
