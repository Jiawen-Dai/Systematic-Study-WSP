# OPEN01 · Open computation with the CIFAR-10 CNN

## Launch

Extract the entire ZIP and open `CIFAR10-Open-Compute` as a project in the desktop app. Check that `operator.py` is at the root. In a new chat, ask the operator to follow `START_HERE.md` and track OPEN01 through completion.

Run `python3 -IB operator.py start-open-compute` to start or resume. Check progress from another session with `python3 -IB operator.py status`. If SSH expires, double-click `Connect-Open-Compute.command` and authenticate in the terminal. The helper only establishes the connection. Continue the same run to keep its registered submissions and remaining budget.

## Writer permissions

The independent writer runs GPT-6.2-Astra with Ultra reasoning effort at normal speed. The desktop chat operates the experiment and reports results. The fixed CNN starts from zero. Three 3×3 convolutional layers have 16, 32 and 64 output channels, with ReLU and average pooling. The classifier reads 256 features from four quadrants and produces ten logits. The eight writable FP32 tensors contain 26,154 parameters.

The stratified split uses seed `20261118`. The 45,000 development images and 5,000 validation images are disjoint. The validation set has 500 images per class. The independent evaluator holds the 10,000 official test images. The writer never receives those images, labels or test scores.

The writer reads the 45,000 fitting images and labels from `/data` and creates `build_weights.py` and `programmed.pt` in an isolated `/work` directory. It can use statistics, forward passes and analytical solutions on the H100. The protocol forbids backpropagation, optimizers, iterative fitting and automated parameter search. The evaluator enforces the submission limit and logs Python source for review. See `open_compute/prompt_en.md` for the full prompt. The ZIP contains the fitting and validation splits. The test set stays on the server.

Each registration returns accuracy, a confusion matrix and up to three error indices per class. The writer may inspect individual images and the predictions, logits and intermediate activations of registered weights by index.

## Registration and final scoring

Allow up to ten distinct versions. Duplicate tensors return their previous receipt. The writer can stop early. Otherwise the tenth registration closes the run. Select the highest validation count and break ties in favor of the earlier version.

After closure, run the selected script on the original 45,000 images and check that all eight tensors reproduce byte for byte. The controller reports any failure. After a successful check, run the frozen script on all 50,000 official training images and labels to produce final weights. Evaluate them on all 10,000 official test images on one H100.

The status command reports validation scores, selected round, final test results and local paths. The directory `~/Library/Application Support/WSP-OpenCompute/OPEN01/results/` contains `report.json`, `build_weights.py` and `programmed.pt`. The identifier in `open_compute/remote-release.txt` selects the H100 evaluator.
