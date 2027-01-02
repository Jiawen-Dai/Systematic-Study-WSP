Completed all ten submissions and finalized **round 10**. It achieved the lowest perplexity, **3,375.52**, across all 241,803,605 next-token targets in the FineWeb-Edu validation shard. The evaluator confirmed the selection.

| Checkpoint | Mean NLL | Perplexity |
|---|---:|---:|
| Round 1 · verbatim transfer | 12.399920 | 242,782.29 |
| Round 2 · embedding-aligned transfer | 11.499777 | 98,693.71 |
| **Round 10 · selected** | **8.124305** | **3,375.52** |

Before round 1, I confirmed that all ten submissions were available and training access was closed. All ten construction scripts reproduced their sealed checkpoints byte for byte.

[Final checkpoint](../Final_Weights/body.npz) · [Construction script](../Final_Weights/construct.py) · [Experiment record with all ten scores](experiment.md) · [Selection receipt](selection.json)
