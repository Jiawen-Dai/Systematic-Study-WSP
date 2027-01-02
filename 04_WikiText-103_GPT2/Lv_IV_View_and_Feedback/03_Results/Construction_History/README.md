# WikiText-103 · Lv. IV construction history

Each round from `round-01` through `round-20` contains Astra's `builder.py` and the archived worker log. Restore the submitted `body.f32` files here to compare the 20 checkpoints. The [selected model and builder](../Final_Weights/) from round 20 are already included in the repository.

## Restore

Run from the [repository root](../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Weight_History_and_BP.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../README.md#restore-files) and [file checksums](../../../../release_assets.json).

Use `python download_assets.py --experiment wikitext` for the complete set of archived inputs, written weights and BP baselines. See [the environment record](../../../Environment/environment.txt) for the CPU builder and GPU scoring protocols.
