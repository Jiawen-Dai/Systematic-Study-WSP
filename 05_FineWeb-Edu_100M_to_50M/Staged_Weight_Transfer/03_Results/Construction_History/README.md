# FineWeb-Edu staged transfer history

The ten round folders contain the construction programs and evaluation receipts. The [selected round 10 body and script](../Final_Weights/) are included. Restore the ten original `body.npz` files, inputs and validation shard to verify the full history.

## Restore

Run from the [repository root](../../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --experiment fineweb-transfer
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `FineWeb_Sandbox_and_Weights.zip` | 1,336.2 MiB | 14 | FineWeb-Edu task document, transfer inputs and ten submitted bodies |
| `FineWeb_Validation_Data.zip` | 428.3 MiB | 1 | FineWeb-Edu validation shard 139 |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../../README.md#restore-files) and [file checksums](../../../../release_assets.json).

## Rebuild and compare

From the repository root, run the following commands with Python 3.10+. The verifier checks the inputs and validation shard, rebuilds the submitted weights in temporary directories and compares SHA-256 digests. See [the environment record](../../../Environment/environment.txt) for GPU rescoring.

```sh
python -m pip install numpy==2.2.6
python 05_FineWeb-Edu_100M_to_50M/Shared_Evaluation/Evaluation_Code/reproduce.py --rebuild
```
