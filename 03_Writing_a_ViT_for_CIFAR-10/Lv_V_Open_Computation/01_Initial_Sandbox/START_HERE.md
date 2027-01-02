Start the CIFAR-10 experiment VITOPEN01 (open computation with a three-block ViT) from the project root. Keep the session running and follow the run to completion.

```sh
python3 -IB operator.py start-vit3-open
```

Use this chat to operate the experiment and report its results. The launcher creates an independent Astra 6.2 Ultra writer at normal speed. On one H100 the writer follows the fixed prompt, starts from zero, runs forward passes, registers, validates and revises each version. The writer must register an intervention prediction before receiving feedback for each version. Count the first version toward the limit of ten. The writer decides whether to use the 45,000 fitting examples to compute parameters. Do not supply earlier weights, results or strategies, or design candidates for the writer.

Check progress in a separate session with `python3 -IB operator.py status`. If SSH expires, ask me to double-click `Connect-Evaluator.command` in this project and sign in through the terminal. Continue the same VITOPEN01 run.

Use the submission notes, the changes between the archived scripts and the validation records to tabulate every registered version, including regressions. Give the round, the parameters or computations changed, the reason the writer recorded, the validation count and accuracy, and the change in percentage points from the preceding round. Describe round 1 as the initial design. Mark any missing motivation as “unrecorded.”

Identify which tensors the archived scripts compute from fitting images, labels or forward outputs and which the writer assigned directly. Identify the parts of mixed tensors. Flag cases where the records do not establish the source.

Report the selected round separately. Quote its prediction and give the actual parameter and slice, the mean target logit on the specified validation class before and after intervention, the change and whether its direction matched. Explain which part of the prediction the intervention tested. Preserve an inconclusive result as recorded. Give the correct count and accuracy for the same archived weights on 10,000 test images. Provide local links to the selected weights, construction script and full report.
