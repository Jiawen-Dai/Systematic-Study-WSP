# WikiText-103 frozen assets and training data

The [asset manifest](v2/manifest.json), tokenizer, position embeddings and test tokens are in the repository. The release supplies the remaining three files. Keep the `v2/` layout for evaluation and training.

| Local path | File size |
| --- | ---: |
| `v2/frozen/wte.npy` | 147.24 MiB |
| `v2/train/tokens.npy` | 228.35 MiB |
| `v2/train/train.txt` | 517.75 MiB |

## Restore

Run from the [repository root](../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Data.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../README.md#restore-files) and [file checksums](../../release_assets.json).
