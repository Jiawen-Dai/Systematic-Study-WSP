# Original WikiText-103 training

The [training notes](BP-training.md) cover the baseline. The selected weights ZIP supplies `best.f32`. The history and BP ZIP adds the epoch snapshots, final body and PyTorch checkpoints. Restore the full group for the frozen data as well.

## Restore

Run from the [repository root](../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --experiment wikitext
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |
| `WikiText_Selected_Weights.zip` | 188.9 MiB | 5 | WikiText BP steps 100, 101, 298 and 299 and the original best BP body |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../README.md#restore-files) and [file checksums](../../../release_assets.json).
