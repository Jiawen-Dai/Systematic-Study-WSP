# CIFAR-10 Python batches

Restore `data_batch_1` through `data_batch_5` and `test_batch` beside `batches.meta`. Keep the original order of the training batches when applying the shared splits.

## Restore

Run from the [repository root](../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset CIFAR10_Data.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `CIFAR10_Data.zip` | 160.7 MiB | 6 | CIFAR-10 Python batches shared by the three vision experiments |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../README.md#restore-files) and [file checksums](../../release_assets.json).
