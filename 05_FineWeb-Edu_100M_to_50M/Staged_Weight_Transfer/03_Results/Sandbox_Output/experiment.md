# FineWeb-Edu weight transfer

Round 10 achieved the lowest full-validation perplexity of the ten sealed checkpoints (3,375.5212, mean NLL 8.12430502). On that basis it is the final checkpoint.

## Full-shard results

The organizer scored each checkpoint on the same 241,803,605 next-token targets in FineWeb-Edu validation shard 139. PPL is the exponential of mean negative log-likelihood. Each score measures the combined changes in that round.

| Round | Mean NLL | PPL | Revision |
|---:|---:|---:|---|
| [1](../Construction_History/round-01/receipt.json) | 12.399920 | 242,782.29 | Copy matched heads and feed-forward slices from eight teacher blocks. |
| [2](../Construction_History/round-02/receipt.json) | 11.499777 | 98,693.71 | Align the full vocabulary tables with orthogonal Procrustes and rank heads and neurons by projected weight norms. |
| [3](../Construction_History/round-03/receipt.json) | 10.895972 | 53,958.58 | Use 64 pairs of final-block feed-forward units for a shared preference derived from vocabulary row indices. |
| [4](../Construction_History/round-04/receipt.json) | 10.174388 | 26,222.89 | Choose the shared residual subspace using teacher reader and writer matrices and weight the embedding alignment by row index. |
| [5](../Construction_History/round-05/receipt.json) | 10.016085 | 22,383.62 | Shift the output away from the tail-row centroid and reduce the final normalization gain. |
| [6](../Construction_History/round-06/receipt.json) | 9.576706 | 14,424.83 | Emphasize distinctive embedding rows and fit the first attention reader directly to corresponding row directions. |
| [7](../Construction_History/round-07/receipt.json) | 8.650173 | 5,711.14 | Use embedding distances in both models to rank vocabulary rows for the shared preference and lower the output gain. |
| [8](../Construction_History/round-08/receipt.json) | 9.048776 | 8,508.12 | Pool feed-forward units across skipped depths and recover discarded quadratic coefficients in the retained output weights. |
| [9](../Construction_History/round-09/receipt.json) | 8.226065 | 3,737.10 | Restore round 7's feed-forward units and fit an output-specific write map into the final three blocks. |
| [10](../Construction_History/round-10/receipt.json) | 8.124305 | 3,375.52 | Apply the output map more gradually, strengthen the shared preference and set the final gain from its fitted norm. |

## Permissions and reproducibility

Initial evaluator status showed zero submissions, ten remaining and training access closed. The round 1 receipt contained no scores. The evaluator released both initial scores and opened training access after round 2.

One authorized 2,048-token training window was inspected in round 3. Its descriptive count was 949 distinct token IDs. The construction scripts use only supplied parameter files and fixed formulas. All model forward passes and scoring were left to the evaluator.

Each round directory contains its submitted backbone, standalone construction script and evaluator receipt with the pre-scoring method note. Running each script again from `run/` with the supplied NumPy environment reproduced its checkpoint byte for byte. All ten source and checkpoint hashes match the evaluator receipts. The frozen student embedding and teacher archive match their supplied SHA-256 values.

[Final backbone](../Final_Weights/body.npz) · [Construction script](../Final_Weights/construct.py) · [Final selection receipt](selection.json)
