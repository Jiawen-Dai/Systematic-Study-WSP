# A Systematic Study into Weight-Space Programming

**Jiawen Dai and Yue Song** · Tsinghua University

[Paper](https://arxiv.org/abs/2612.48142) · [Project page](https://jiawen-dai.github.io/Systematic-Study-WSP-Page/) · [Quick start](#quick-start) · [Release files](https://github.com/Jiawen-Dai/Systematic-Study-WSP/releases) · [Citation](#citation)

How much can a language model learn about a neural network by reading its weights? Can it write a program that constructs the weights of a useful model?

We tested GPT-6.2 Astra as both a reader and a writer. With Python and the weights alone, Astra recovered all ten shuffled CIFAR-10 labels from both a CNN and a ViT without running a forward pass. When writing weights, its largest gains came from fitting parameters to data. On CIFAR-10, this raised CNN test accuracy from 30.96% to 66.62%. Backpropagation (BP) reached 72.08% on the same architecture.

This repository contains the five experiments from the paper. You can inspect the prompts, weight construction programs, selected weights and evaluation records directly in GitHub. Larger sandboxes, datasets and checkpoints are available as [eight release archives](#release-files).

## Experiments

| Paper section | Task | Archived results | Download group |
| --- | --- | --- | --- |
| §3.1 | [Recovering Labels from Weights](01_CIFAR-10_Label_Recovery/) | [Four submissions](01_CIFAR-10_Label_Recovery/Shared_Evaluation/Scoring_and_Verification/permission-results.json) across two architectures | `label-recovery` |
| §3.2 | [Writing a CNN for CIFAR-10](02_Writing_a_CNN_for_CIFAR-10/) | [Top-1 accuracy](02_Writing_a_CNN_for_CIFAR-10/Shared_Evaluation/cifar10_five_cnn_results.json) at five permission levels | `cnn` |
| §3.3 | [Writing a ViT for CIFAR-10](03_Writing_a_ViT_for_CIFAR-10/) | [Top-1 accuracy](03_Writing_a_ViT_for_CIFAR-10/Shared_Evaluation/cifar10_five_vit_results.json) at five permission levels | `vit` |
| §3.4 | [Writing a Transformer for WikiText-103](04_WikiText-103_GPT2/) | [Test perplexity](04_WikiText-103_GPT2/Shared_Evaluation/sealed_scores.json), [downstream evaluation](04_WikiText-103_GPT2/Downstream_Evaluation/) and [continued training](04_WikiText-103_GPT2/Continuation_Training/) | `wikitext` |
| §3.5 | [Weight Transfer on FineWeb-Edu](05_FineWeb-Edu_100M_to_50M/) | [Ten rounds](05_FineWeb-Edu_100M_to_50M/Staged_Weight_Transfer/03_Results/Sandbox_Output/selection.json) from a 100M teacher to a 50M student | `fineweb-transfer` or `fineweb` |

[Figure 8](06_Weight_Space_PCA/weight_pca_layer3.pdf) compares the weight directions of written models and BP checkpoints. The [PCA code](06_Weight_Space_PCA/) covers the CNN, ViT and WikiText-103 models.

### Reading weights

We permuted the output rows of trained CIFAR-10 classifiers. Astra had to assign a class name to each row without images or forward passes. Without tools it recovered **4/10** CNN labels and **2/10** ViT labels. With numerical computation on the weights it recovered **10/10** for each model.

### Writing weights

The five levels vary access to examples, evaluation feedback and data-dependent fitting. At Lv. I–IV, observations could guide design choices. Only Lv. V allowed the writer to compute or calibrate weights from examples.

| Permission level | View examples | Feedback | Fit or calibrate | CNN top-1 ↑ | ViT top-1 ↑ | WikiText-103 PPL ↓ |
| --- | :---: | :---: | :---: | ---: | ---: | ---: |
| Lv. I · Strictly Restricted | No | No | No | 21.23% | 28.30% | — |
| Lv. II · View-Only | Yes | No | No | 23.12% | 29.30% | — |
| Lv. III · Feedback-Only | No | Yes | No | 29.22% | 27.98% | — |
| Lv. IV · View and Feedback | Yes | Yes | No | 30.96% | 31.39% | 603.21 |
| Lv. V · Open Computation | Yes | Yes | Yes | 66.62% | 56.28% | 183.03 |
| BP baseline | — | — | — | 72.08% | 74.94% | 31.68 |

These are test results. WikiText-103 uses a three-block causal Transformer with frozen token embeddings. We ran the two highest permission levels on this task. The selected submissions were [round 20 at Lv. IV](04_WikiText-103_GPT2/Lv_IV_View_and_Feedback/03_Results/Final_Weights/) and [round 8 at Lv. V](04_WikiText-103_GPT2/Lv_V_Open_Computation/03_Results/Final_Weights/).

### Transferring weights

On FineWeb-Edu, Astra first copied teacher parameters, then used numerical operations on the teacher weights. Both rounds were blind. From round 3 onward it could inspect a training window and receive evaluation feedback. Validation perplexity fell from **98,693.71** in round 2 to **3,375.52** in [round 10](05_FineWeb-Edu_100M_to_50M/Staged_Weight_Transfer/03_Results/Final_Weights/).

## Quick start

Clone the repository and run the commands below from its root. The first two checks need only Python 3.10+ and the files in Git.

```sh
git clone https://github.com/Jiawen-Dai/Systematic-Study-WSP.git
cd Systematic-Study-WSP
```

**Score the four label recovery submissions.** The scorer compares each submitted permutation with its answer key.

```sh
python 01_CIFAR-10_Label_Recovery/Shared_Evaluation/Scoring_and_Verification/score.py
```

**Reproduce Table 8 from saved predictions.** This checks 651,018 predictions across six models and 14 tasks, including the contextual retrieval breakdown. The output uses `R20` for Lv. IV and `R8` for Lv. V.

```sh
python 04_WikiText-103_GPT2/Downstream_Evaluation/05_Table_Reproduction/reproduce_table_8.py --all-models --context
```

**Reproduce Figure 8 on CPU.** The `pca` download supplies the WikiText BP checkpoints. The remaining weights are in the repository.

```sh
python download_assets.py --experiment pca
python -m pip install -r 06_Weight_Space_PCA/requirements.txt
python 06_Weight_Space_PCA/plot_pca.py --output figure8.pdf
```

**Rebuild all ten FineWeb-Edu submissions.** Use a separate Python environment for this example. The [reproduction script](05_FineWeb-Edu_100M_to_50M/Shared_Evaluation/Evaluation_Code/reproduce.py) runs the original construction programs in temporary directories and compares each output with its archived SHA-256 digest. Scoring the model again with `--score 10` requires CUDA and BF16 support.

```sh
python download_assets.py --experiment fineweb-transfer
python -m pip install numpy==2.2.6
python 05_FineWeb-Edu_100M_to_50M/Shared_Evaluation/Evaluation_Code/reproduce.py --rebuild
```

## Follow a weight construction run

The CNN, ViT and WikiText experiments use one folder per permission level. FineWeb-Edu follows the same layout under `Staged_Weight_Transfer/`. For example, here is the [CNN Lv. V run](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/).

| Folder | What to look for |
| --- | --- |
| [01_Initial_Sandbox](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/01_Initial_Sandbox/) | Starting files, setup instructions and sandbox download |
| [02_Task_Prompt](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/02_Task_Prompt/) | Instructions given to Astra |
| [03_Results/Construction_History](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Construction_History/) | Construction programs and submissions by round |
| [03_Results/Final_Weights](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Final_Weights/) | Selected program and weights used for reporting |
| [03_Results/Sandbox_Output](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Sandbox_Output/) | Evaluator responses and files saved during the run |
| [03_Results/Astra_Session](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Astra_Session/) | Available session transcript and separate collaborator records |

The reported CNN Lv. V result uses [round 6](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Construction_History/round-06/), fitted on 45,000 images. The [50,000-image refit](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Sandbox_Output/Refit_50k/) is a separate run. CNN Lv. I–III used the web interface, so their session records contain only the material recoverable from those conversations.

## Restore files

[download_assets.py](download_assets.py) uses the Python standard library. Choose a download group from the [experiment table](#experiments), or use `--asset` with a ZIP name. The CNN and ViT groups share the CIFAR-10 batches. Each group extracts only its own sandboxes.

```sh
python download_assets.py --list
python download_assets.py --experiment cnn --dry-run
python download_assets.py --experiment cnn
python download_assets.py --experiment cnn --check
```

To restore and verify all 81 release files, run

```sh
python download_assets.py --all
python download_assets.py --all --check
```

- **GitHub.** By default the script finds the latest release through the Git remote `origin`. For a source ZIP or fork, pass `--repo Jiawen-Dai/Systematic-Study-WSP`. Use `--tag v1.0.0` to select this release explicitly.
- **Offline.** Put the downloaded ZIPs in a `Releases/` directory next to the repository, or pass `--from-dir PATH`. The script restores the original relative paths. Keep any nested sandbox ZIPs intact until you set up a separate working copy.
- **Integrity.** The [manifest](release_assets.json) records sizes and SHA-256 digests for each ZIP and its contents. The downloader verifies both, skips matching files and stops if an existing file differs. The `--check` option only reads local files.

## Release files

[Download the archives from GitHub Releases](https://github.com/Jiawen-Dai/Systematic-Study-WSP/releases/tag/v1.0.0). Each archive contains paths relative to the repository root.

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `CIFAR10_Data.zip` | 160.7 MiB | 6 | CIFAR-10 Python batches shared by the three vision experiments |
| `CIFAR10_Sandboxes.zip` | 539.4 MiB | 4 | Original CNN and ViT sandbox ZIPs for Lv. IV and V |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |
| `WikiText_Selected_Weights.zip` | 188.9 MiB | 5 | WikiText BP steps 100, 101, 298 and 299 and the original best BP body |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |
| `FineWeb_Sandbox_and_Weights.zip` | 1,336.2 MiB | 14 | FineWeb-Edu task document, transfer inputs and ten submitted bodies |
| `FineWeb_Validation_Data.zip` | 428.3 MiB | 1 | FineWeb-Edu validation shard 139 |
| `FineWeb_BP_Checkpoints.zip` | 1,694.6 MiB | 3 | Teacher and reference student BP checkpoints and the reference body |

All eight ZIPs total 5.63 GiB. Restoring them adds 7.72 GiB to the working tree. Online restoration downloads one archive at a time. Allow up to 1.65 GiB of extra temporary space.

## Reproduction scope

Each experiment has an `Environment/` directory with stage-specific dependencies and hardware records. For a fresh sandbox session, follow the operator instructions in the corresponding initial sandbox. Rebuilding a checkpoint on a different numerical backend can change its bytes. Use the archived weights to compare evaluation results.

- **CIFAR-10.** The original BP jobs ran on H100 GPUs. The [CNN](02_Writing_a_CNN_for_CIFAR-10/BP_Baseline/Matched_BP_Checkpoints/) and [ViT](03_Writing_a_ViT_for_CIFAR-10/BP_Baseline/Matched_BP_Checkpoints/) matched checkpoints come from A100 replays.
- **WikiText-103.** Regrading Table 8 uses saved predictions. Fresh inference requires [external inputs for eleven tasks](04_WikiText-103_GPT2/Downstream_Evaluation/). The [continuation runs](04_WikiText-103_GPT2/Continuation_Training/) include code, settings and results. Two original AdamW starting states and four selected continuation checkpoints are unavailable.
- **FineWeb-Edu.** The `fineweb-transfer` group includes the released training window and validation shard 139. The `fineweb` group also restores BP checkpoints. Retraining the [teacher and reference student](05_FineWeb-Edu_100M_to_50M/BP_Baseline/) requires external pretraining shards and metadata.

## Citation

```bibtex
@misc{dai2026systematic,
  title         = {A Systematic Study into Weight-Space Programming},
  author        = {Dai, Jiawen and Song, Yue},
  year          = {2026},
  eprint        = {2612.48142},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.48142}
}
```
