# WikiText-103 training split

This directory holds `train.txt` and `tokens.npy` after restoration. The same ZIP also supplies the frozen token embedding matrix. The [asset manifest](../manifest.json) describes the data.

## Restore

Run from the [repository root](../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Data.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../README.md#restore-files) and [file checksums](../../../../release_assets.json).
