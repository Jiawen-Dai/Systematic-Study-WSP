# Early WikiText BP checkpoints

One single-GPU replay covers both model comparisons. Preserve seed 3407, corpus order and shuffling, the frozen GPT-2 token and position tables, a global batch of 64 sequences and the original 7,308-step learning-rate schedule. The checkpoint windows only determine when to save and stop.

| Reference | Every 5 updates | Every update | Checkpoints |
| --- | --- | --- | --- |
| Level IV round 20 | 85–130 | 103–111 | 17 |
| Level V round 8 | 265–355 | 304–312 | 26 |

Run the commands in this directory. Validate the two written backbones, corpus fingerprints, training configuration and save plan with `python -B replay.py wiki check`. Select one H100 with `CUDA_VISIBLE_DEVICES`.

```sh
python replay.py wiki train --name wiki-reproduction
python replay.py wiki match --name wiki-reproduction
```

Each directory accepts one new training run. To start another run, pass the same new `--name` to both commands. Repeat the match command to resume scoring. Completed scores are keyed by model and protocol fingerprints.

Evaluate round 20, round 8 and all candidate checkpoints on the same 251,047 validation targets. Rank by absolute mean NLL difference, equivalent to absolute log-PPL difference, breaking ties by the earlier step. The report compares replay and original hashes and validation PPLs at steps 1 and 250.

Pair `step_*.f32` with the original frozen tables. Each `runs/<name>/matches.json` records measured perplexities, relative gaps, whether the candidates bracket the target, selected paths and SHA-256 hashes. See `train/` for weights and `scores/` for receipts. Replays may vary, so use the measured validation scores for pairing.
