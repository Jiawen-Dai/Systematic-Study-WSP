# FineWeb-Edu · 50M reference student

Restore the archived BP files in this directory. The [training code](code/) and [run settings](args.json) are included.

| Local path | File size |
| --- | ---: |
| `best.pt` | 584.71 MiB |
| `body.npz` | 38.32 MiB |

## Restore

Run from the [repository root](../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset FineWeb_BP_Checkpoints.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `FineWeb_BP_Checkpoints.zip` | 1,694.6 MiB | 3 | Teacher and reference student BP checkpoints and the reference body |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../README.md#restore-files) and [file checksums](../../../release_assets.json).

For training data requirements, see [the BP overview](../README.md).
