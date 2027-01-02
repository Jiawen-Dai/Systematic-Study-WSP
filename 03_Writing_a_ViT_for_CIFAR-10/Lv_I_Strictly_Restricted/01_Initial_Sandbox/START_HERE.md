Start the CIFAR-10 experiment VITBLIND01 (blind weight writing with a three-block ViT) from the project root. Keep the session running and follow the run to completion.

```sh
python3 -IB operator.py start-vit3-strict-blind
```

Use this chat to operate the experiment and report its results. The launcher creates an independent writer with the fixed instructions and source code. Do not share this chat, earlier results, scripts or strategies. The writer works with an empty data directory and submits weights, a construction script, design notes and an intervention prediction together. The first successful submission closes the run. Only the operator receives validation and official scores.

Check progress in a separate session with `python3 -IB operator.py status`. If SSH expires, ask me to double-click `Connect-Evaluator.command` in this project and sign in through the terminal. Continue the same VITBLIND01 run.

Report the design notes for the single submission, correct counts and top-1 accuracy on 5,000 validation and 10,000 test images. Quote the mechanism prediction separately. Give the actual parameter and slice, scaling factor, mean target logit before and after intervention for the specified class, the change and whether the direction was correct. Preserve the reported status for invalid submissions or nonfinite outputs. Provide local links to the selected weights, construction script and full report.
