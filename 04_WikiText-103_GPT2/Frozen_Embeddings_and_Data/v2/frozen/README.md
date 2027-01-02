# WikiText-103 frozen embeddings

The release adds the token embedding table `wte.npy` beside the position table `wpe.npy`. Both remain frozen in the model. Restore them before running inference.

## Restore

Run from the [repository root](../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Data.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../README.md#restore-files) and [file checksums](../../../../release_assets.json).
