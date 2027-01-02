# VITFWD01 · Feedback-only ViT

The evaluator uses the same 320 training examples as the view-only run, 32 per class. They are hidden from the writer, which may only construct weights and check them statically. After each successful independent rebuild the evaluator returns the correct count, top-1 accuracy, mean cross-entropy per image to six decimal places and a 10×10 confusion matrix. Rows indicate the true class and columns the predicted class.

The budget covers up to ten distinct versions including the first. The writer may close early. Rank by the number correct on the 320 examples, then by lower unrounded mean cross-entropy, then by earlier registration. Archive each score and script.

## Operation and archiving

The operator controls the ZIP. Open the extracted `CIFAR10-ViT3-Forward-Feedback` project in the desktop app and ask a new chat to follow `START_HERE.md` and track VITFWD01 until the weights are archived.

All ViT conditions use the same fixed three-block architecture and zero initialization, an independent Astra 6.2 Ultra writer at normal speed and one H100. Each sandbox Python call has a 15-minute limit. Register the construction notes and mechanism prediction with the submission and retain them in the archive.

The run ends at closure. Save the selected `programmed.pt`, reproducible `build_weights.py` and `report.json` in `~/Library/Application Support/WSP-ViT3-Forward-Feedback/VITFWD01/results/`. Evaluate the full training and official test sets later in the joint evaluation.
