# WikiText-103 BP weights

Use [the selected checkpoints](Matched_BP_Checkpoints/checkpoints/) for the released BP comparisons. [Original training](Original_Training/BP-training.md) describes the baseline. The [matched replay notes](Matched_BP_Checkpoints/README.md) document the earlier search.

The full WikiText group restores the frozen assets, BP runs and written models' round histories. Some evaluation scripts follow the original paths under `Matched_BP_Checkpoints/runs/`, so keep these copies in place.

## Restore

Run from the [repository root](../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --experiment wikitext
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |
| `WikiText_Selected_Weights.zip` | 188.9 MiB | 5 | WikiText BP steps 100, 101, 298 and 299 and the original best BP body |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../README.md#restore-files) and [file checksums](../../release_assets.json).

For Figure 8 alone, use `python download_assets.py --experiment pca`. The released flat weights do not contain the original optimizer states needed for exact continuation.
