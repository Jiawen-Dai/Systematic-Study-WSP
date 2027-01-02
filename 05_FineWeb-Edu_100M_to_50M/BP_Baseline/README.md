# FineWeb-Edu BP checkpoints

The release pairs the 100M teacher and 50M reference student with the training code and logs stored here. The teacher parameters supplied to Astra are in the separate [initial sandbox](../Staged_Weight_Transfer/01_Initial_Sandbox/).

| Local path | File size |
| --- | ---: |
| `Reference_Student_50M/best.pt` | 584.71 MiB |
| `Reference_Student_50M/body.npz` | 38.32 MiB |
| `Teacher_100M/best.pt` | 1,192.80 MiB |

## Restore

Run from the [repository root](../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset FineWeb_BP_Checkpoints.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `FineWeb_BP_Checkpoints.zip` | 1,694.6 MiB | 3 | Teacher and reference student BP checkpoints and the reference body |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../README.md#restore-files) and [file checksums](../../release_assets.json).

Set `WSP_FINEWEB_DATA` to the external dataset directory with the 139 training shards and `meta.json` for BP training. See [the environment record](../Environment/environment.txt). The `fineweb-transfer` group covers the staged experiment without downloading the BP models.
