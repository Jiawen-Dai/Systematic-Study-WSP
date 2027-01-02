# FineWeb-Edu validation shard 139

Restore `fineweb_edu_100bt_139_text_document.bin` in this directory. Full-shard scoring uses the supplied token order. The validation file is also checked during the ten-round rebuild.

## Restore

Run from the [repository root](../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset FineWeb_Validation_Data.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `FineWeb_Validation_Data.zip` | 428.3 MiB | 1 | FineWeb-Edu validation shard 139 |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../README.md#restore-files) and [file checksums](../../../release_assets.json).

To include the transfer inputs and submissions, run `python download_assets.py --experiment fineweb-transfer` from the repository root.
