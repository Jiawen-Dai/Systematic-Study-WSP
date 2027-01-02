# FineWeb-Edu initial sandbox

The original `TASK.docx` is the standalone task document with an embedded input archive. The working copy under `run/` uses the same task inputs. Restore the files below before starting. The [task prompt](../02_Task_Prompt/TASK.txt) and the smaller configuration files are already available.

| Local path | File size |
| --- | ---: |
| `TASK.docx` | 467.35 MiB |
| `run/inputs/student_body_zero.npz` | 38.32 MiB |
| `run/inputs/student_embedding.npy` | 156.56 MiB |
| `run/inputs/teacher.npz` | 397.57 MiB |

## Restore

Run from the [repository root](../../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --asset FineWeb_Sandbox_and_Weights.zip
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `FineWeb_Sandbox_and_Weights.zip` | 1,336.2 MiB | 14 | FineWeb-Edu task document, transfer inputs and ten submitted bodies |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../../README.md#restore-files) and [file checksums](../../../release_assets.json).

For a new session, start from a separate copy of `run/` and follow the staged permissions in the prompt. To verify the archived rounds, use `python download_assets.py --experiment fineweb-transfer` to include the validation shard.
