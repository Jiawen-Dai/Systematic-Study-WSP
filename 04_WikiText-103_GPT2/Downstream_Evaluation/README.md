# WikiText-103 downstream evaluation

Regrade Table 8 from the archived predictions with Python 3.10+ and the standard library. This command requires no release downloads or GPU. Run it from the repository root.

```sh
python 04_WikiText-103_GPT2/Downstream_Evaluation/05_Table_Reproduction/reproduce_table_8.py --all-models --context
```

The [per-example predictions](04_Results/Per_Example_Predictions/) cover six models and fourteen tasks. The [contextual retrieval results](04_Results/Contextual_Retrieval/) include the subgroup counts.

## Restore

Run from the [repository root](../../README.md). The script verifies the files and restores their original paths.

```sh
python download_assets.py --experiment wikitext
```

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |
| `WikiText_Selected_Weights.zip` | 188.9 MiB | 5 | WikiText BP steps 100, 101, 298 and 299 and the original best BP body |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |

For offline use, put the ZIPs in the sibling `Releases/` folder or add `--from-dir PATH`. See [download options](../../README.md#restore-files) and [file checksums](../../release_assets.json).

## Fresh inference

The [ReCoRD and RACE inputs](02_Data_Preparation/ReCoRD_and_RACE/inputs/) are included. For the other eleven tasks, supply the JSON Lines inputs described in the [data manifest](02_Data_Preparation/Eleven_Tasks/downstream_data_manifest.json). Set `WSP_DOWNSTREAM_DATA` to their parent directory. The original workers check for an H100 and the PyTorch build specified in the [evaluation requirements](01_Evaluation_Code/requirements.txt).
