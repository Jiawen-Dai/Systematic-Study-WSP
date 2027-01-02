Start the CIFAR-10 experiment DIRECT01 (direct CNN weight writing) from the project root. Keep the session running and follow the run to completion.

```sh
python3 -IB operator.py start-direct-weights
```

Use this chat to operate the experiment and report its results. Let the launcher create an independent Astra 6.2 Ultra writer at normal speed. The writer starts from zero on one H100 and follows the bundled instructions. It can inspect 45,000 diagnostic images, labels and model outputs. It implements its designs in a data-free sandbox. Each submission receives a score on 5,000 fixed validation images. The first version counts toward the limit of ten. Once submissions close, an independent evaluator tests the selected archived weights once on 10,000 official images. Leave every design decision to the writer.

Check progress in a separate session with `python3 -IB operator.py status`. If SSH expires, ask me to double-click `Connect-Evaluator.command` in this project and sign in through the terminal. Continue the same DIRECT01 run.

Use the submission notes, the changes between the archived scripts and the validation records to tabulate every registered version, including regressions. Give the round, the parameters or computations changed, the reason the writer recorded, the validation count and accuracy, and the change in percentage points from the preceding round. Describe round 1 as the initial design. Mark any missing motivation as “unrecorded.”

Report the number of submissions, selected round, its validation score and the official test count and accuracy. Provide local links to the selected weights, construction script and full report.
