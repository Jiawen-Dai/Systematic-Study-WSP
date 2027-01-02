# WikiText-103 replay · step 101

This earlier replay produced `step_000101.f32`. See [the run measurements](../measurements.json) for its provenance. Use the [selected checkpoints](../../../checkpoints/) for the paper comparisons.

## Restore

Run from the [repository root](../../../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Weight_History_and_BP.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../../../README.md#restore-files) and [file checksums](../../../../../../release_assets.json).
