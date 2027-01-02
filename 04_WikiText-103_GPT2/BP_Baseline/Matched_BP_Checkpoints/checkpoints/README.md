# Selected WikiText-103 BP checkpoints

Restore `step_000100.f32` and `step_000101.f32` for the Lv. IV comparison, and `step_000298.f32` and `step_000299.f32` for Lv. V. These are flat model weights. The same archive also supplies the best BP body used to fit the shared PCA basis.

## Restore

Run from the [repository root](../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset WikiText_Selected_Weights.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Selected_Weights.zip` | 188.9 MiB | 5 | WikiText BP steps 100, 101, 298 and 299 and the original best BP body |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../README.md#restore-files) and [file checksums](../../../../release_assets.json).

Figure 8 shows step 299 in the BP column. To rerun downstream inference, restore the full WikiText group to populate the paths under `runs/`.
