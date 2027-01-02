# CIFAR-10 CNN · Lv. IV initial sandbox

The original experiment started from `CIFAR10-Direct-Weights.zip` (134.86 MiB). The [operator instructions](OPERATOR.md) and [starting prompt](START_HERE.md) are included here. The command below restores both large CNN sandbox ZIPs and the shared CIFAR-10 batches.

## Restore

Run from the [repository root](../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --experiment cnn
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `CIFAR10_Data.zip` | 160.7 MiB | 6 | CIFAR-10 Python batches shared by the three vision experiments |
| `CIFAR10_Sandboxes.zip` | 539.4 MiB | 4 | Original CNN and ViT sandbox ZIPs for Lv. IV and V |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../README.md#restore-files) and [file checksums](../../../release_assets.json).

## Start a fresh session

Extract `CIFAR10-Direct-Weights.zip` into a separate working directory. Open `CIFAR10-Direct-Weights/`, where `operator.py` lives. Follow [OPERATOR.md](OPERATOR.md) before running the command in [START_HERE.md](START_HERE.md). Use your own evaluation host and environment settings as described in [the environment record](../../Environment/environment.txt).

[Selected weights](../03_Results/Final_Weights/) and [the construction history](../03_Results/Construction_History/) can be inspected without launching the sandbox.
