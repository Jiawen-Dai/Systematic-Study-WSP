# WikiText-103 matched BP replay

The replay files in this folder cover steps 100, 103, 295 and 300.

| Local path | File size |
| --- | ---: |
| `step_000100.f32` | 40.59 MiB |
| `step_000103.f32` | 40.59 MiB |
| `step_000295.f32` | 40.59 MiB |
| `step_000300.f32` | 40.59 MiB |

## Restore

Run from the [repository root](../../../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Weight_History_and_BP.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../../../README.md#restore-files) and [file checksums](../../../../../../release_assets.json).
