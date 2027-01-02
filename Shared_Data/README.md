# CIFAR-10 data

The split indices in `CIFAR-10_Splits/` are included in the repository. Restore the five Python training batches and the official test batch to `cifar-10-batches-py/` for vision training and evaluation. Label recovery scoring can run without these batches.

## Restore

Run from the [repository root](../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset CIFAR10_Data.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `CIFAR10_Data.zip` | 160.7 MiB | 6 | CIFAR-10 Python batches shared by the three vision experiments |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../README.md#restore-files) and [file checksums](../release_assets.json).
