# WikiText-103 matched BP replay

The dense replay retains four weights from 62 scored candidates. The [selection record](../selection.json) includes the scores and hashes of all candidates.

| Local path | File size |
| --- | ---: |
| `step_000100.f32` | 40.59 MiB |
| `step_000101.f32` | 40.59 MiB |
| `step_000298.f32` | 40.59 MiB |
| `step_000299.f32` | 40.59 MiB |

## Restore

Run from the [repository root](../../../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Weight_History_and_BP.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../../../README.md#restore-files) and [file checksums](../../../../../../release_assets.json).
