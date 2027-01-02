Start the CIFAR-10 experiment VITFWD01 (feedback-only ViT) from the project root. Keep the session running and follow the run to completion.

```sh
python3 -IB operator.py start-vit3-forward-feedback
```

Use this chat to operate the experiment and report its results. Use the independent writer created by the launcher and the fixed task prompt. Use the original 320 examples, 32 per class. Do not give the writer any previous results, strategies or weights. Allow up to ten distinct versions including the first, with early closure permitted. Rank by number correct on the 320 examples, then by lower unrounded mean cross-entropy, then by earlier submission. Archive all round scores and scripts.

Check progress in a separate session with `python3 -IB operator.py status`. If SSH expires, ask me to double-click `Connect-Evaluator.command` in this project and sign in through the terminal. Continue the same VITFWD01 run.

Report the actual number of submissions, selected round and construction notes. Provide local links to the selected weights, construction script and full report. Defer scoring on the full training and official test sets to the joint evaluation.
