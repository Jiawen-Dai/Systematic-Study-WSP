<h1 align="center">A Systematic Study into Weight-Space Programming</h1>

<p align="center">
  <b>Jiawen Dai</b> &nbsp; and &nbsp; <b>Yue Song</b><br>
  College of AI, Tsinghua University
</p>

<p align="center">
  <a href="https://jiawen-dai.github.io/Systematic-Study-WSP-Page/"><img src="figure/links/project.svg" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.48142"><img src="figure/links/arxiv.svg" alt="arXiv 2612.48142"></a>
  <a href="https://arxiv.org/pdf/2612.48142"><img src="figure/links/paper.svg" alt="Paper PDF"></a>
  <a href="https://github.com/Jiawen-Dai/Systematic-Study-WSP/releases/tag/v1.0.0"><img src="figure/links/release.svg" alt="Release v1.0.0"></a>
</p>

<p align="center">
  <a href="figure/overview.pdf"><img src="figure/overview.svg" width="600" alt="A language model reads and writes neural network weights for image classification, next-token prediction and transfer to a smaller model."></a>
</p>

<p align="center">
  We study how well <b>GPT-6.2 Astra</b> can <b>read, write, and transfer neural network weights</b><br>
  across five experiments in computer vision and language modeling.
</p>

<hr>

In **weight-space programming**, an LLM writes code that constructs a neural network’s weights for a given task and architecture. We vary access to computational tools, training examples, and evaluation feedback.

**[CIFAR-10 · Reading weights](01_CIFAR-10_Label_Recovery/).** We shuffled the outputs of a trained CNN and a vision transformer (ViT). By computing directly on their weights, Astra recovered **all ten class labels in both models** without seeing an image or running a forward pass.

**CIFAR-10 · Writing weights.** Astra wrote programs to construct the weights of a [CNN](02_Writing_a_CNN_for_CIFAR-10/) and a [ViT](03_Writing_a_ViT_for_CIFAR-10/). Allowing Astra to fit weights to training data raised test accuracy from **30.96% to 66.62%** for the CNN and **31.39% to 56.28%** for the ViT. Backpropagation (BP) reached 72.08% and 74.94%, respectively.

<p align="center">
  <a href="https://jiawen-dai.github.io/Systematic-Study-WSP-Page/#figure-4"><img src="figure/cnn-filters.svg" width="49%" alt="First-layer CNN filters at levels IV and V and after BP training. The written filters include luminance, color contrast and edge detectors."></a>
  <a href="https://jiawen-dai.github.io/Systematic-Study-WSP-Page/#figure-6"><img src="figure/vit-attention.svg" width="49%" alt="Final-block ViT attention on a ship and a frog. Astra’s heads favor the same regions across the two images, while BP heads shift with the input."></a>
  <br>
  <a href="https://jiawen-dai.github.io/Systematic-Study-WSP-Page/#figure-3"><img src="figure/cnn-loss.svg" width="49%" alt="CNN training cross-entropy. BP matches the level V model’s loss at epoch 2.34."></a>
  <a href="https://jiawen-dai.github.io/Systematic-Study-WSP-Page/#figure-5"><img src="figure/vit-loss.svg" width="49%" alt="ViT training cross-entropy. BP matches the level V model’s loss at epoch 1.59."></a>
</p>

<p align="center">
  <a href="02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Final_Weights/">CNN weights</a> &nbsp;·&nbsp;
  <a href="03_Writing_a_ViT_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Final_Weights/">ViT weights</a>
</p>

**[Writing an LM for WikiText-103](04_WikiText-103_GPT2/).** Astra wrote the weights of a three-block Transformer with frozen embeddings. Test perplexity fell from **603.21** at Lv. IV to **183.03** at Lv. V, where Astra could fit weights to the corpus. Full BP training reached **31.68**.

**[Weight Transfer on FineWeb-Edu](05_FineWeb-Edu_100M_to_50M/).** Using only the weights of a **100M-parameter teacher**, Astra built a **50M-parameter student** that barely outperformed uniform prediction. Starting in round 3, Astra could inspect training text and receive evaluation feedback. Validation perplexity fell from **98,693.71** in round 2 to **3,375.52** in round 10.

## Discussion

**Limits of weight-space programming.** Astra translated domain knowledge into useful features and rules. Its strongest models still depended on fitting weights to data and fell short of fully trained BP models.

**Weight writing and BP yield distinct solutions.** At matched performance, the Lv. V and BP models show similar distributions of CNN kernel directions (top row). Their attention weight directions differ in both the ViT and the language model (bottom two rows).

<p align="center">
  <a href="06_Weight_Space_PCA/weight_pca_layer3.pdf"><img src="figure/weight-directions.png" width="480" alt="Figure 8. Third-layer weight directions for Lv. IV, Lv. V and performance-matched BP. The CNN kernel distributions in the last two columns look similar, while the ViT and language model attention distributions differ."></a>
</p>

<p align="center">
  <b>Figure 8.</b> Third-layer weight directions. Each row uses a shared PCA basis.
</p>

<p align="center">
  <a href="https://jiawen-dai.github.io/Systematic-Study-WSP-Page/#pca"><img src="figure/links/interactive-pca.svg" alt="Explore the interactive PCA"></a>
  <a href="06_Weight_Space_PCA/"><img src="figure/links/pca-code.svg" alt="PCA code"></a>
</p>

**Weight initialization on WikiText-103.** We trained the same Transformer for four epochs with frozen embeddings and three different [backbone initializations](04_WikiText-103_GPT2/Continuation_Training/03_Full_BP/). At the checkpoints selected by validation perplexity, **random initialization** gave the lowest test perplexity (31.68), followed by Astra’s Lv. IV (98.67) and Lv. V (378.93) weights. In a separate [Resumed BP experiment](04_WikiText-103_GPT2/Continuation_Training/04_Resumed_BP/), we swapped in the written weights at matched validation perplexity. Further training improved Lv. IV but degraded Lv. V.

**Contextual retrieval.** At matched validation perplexity, both written models outperformed BP on all five passage-based tasks. Most of the gains came from examples where repeated phrases helped locate the answer.

<details>
<summary><b>Table 8 · Passage-based tasks (%)</b></summary>

ReCoRD uses exact match. The other four tasks use accuracy. [View the full table](https://jiawen-dai.github.io/Systematic-Study-WSP-Page/#table-8).

| Task | Lv. IV | BP 101 | Lv. V | BP 299 |
| --- | ---: | ---: | ---: | ---: |
| RACE-M | 30.36 | 25.70 | 29.46 | 28.62 |
| RACE-H | 28.04 | 24.90 | 25.61 | 24.67 |
| CBT-NE | 37.25 | 12.15 | 34.35 | 20.95 |
| SciQ | 46.90 | 21.80 | 38.00 | 30.10 |
| ReCoRD | 26.24 | 17.00 | 27.53 | 24.91 |
| **Mean** | **33.76** | 20.31 | **30.99** | 25.85 |

</details>

## Experiments

Each experiment includes the task prompts, available Astra session records, evaluation code and results. The selected Astra weights are in the repository. Use the [downloader](#restore-files) for larger sandboxes, datasets, intermediate weights and BP checkpoints.

| Paper | Experiment | Results | Download group |
| --- | --- | --- | --- |
| §3.1 | [Recovering Labels from Weights](01_CIFAR-10_Label_Recovery/) | [Four label maps](01_CIFAR-10_Label_Recovery/Shared_Evaluation/Scoring_and_Verification/permission-results.json) | `label-recovery` |
| §3.2 | [Writing a CNN for CIFAR-10](02_Writing_a_CNN_for_CIFAR-10/) | [Test accuracy](02_Writing_a_CNN_for_CIFAR-10/Shared_Evaluation/cifar10_five_cnn_results.json) | `cnn` |
| §3.3 | [Writing a ViT for CIFAR-10](03_Writing_a_ViT_for_CIFAR-10/) | [Test accuracy](03_Writing_a_ViT_for_CIFAR-10/Shared_Evaluation/cifar10_five_vit_results.json) | `vit` |
| §3.4 | [Writing a Transformer for WikiText-103](04_WikiText-103_GPT2/) | [Perplexity](04_WikiText-103_GPT2/Shared_Evaluation/sealed_scores.json) · [14 tasks](04_WikiText-103_GPT2/Downstream_Evaluation/) | `wikitext` |
| §3.5 | [Weight Transfer on FineWeb-Edu](05_FineWeb-Edu_100M_to_50M/) | [Ten rounds](05_FineWeb-Edu_100M_to_50M/Staged_Weight_Transfer/03_Results/Sandbox_Output/selection.json) | `fineweb-transfer` · `fineweb` |

<details>
<summary><b>Repository structure</b></summary>

```text
Systematic-Study-WSP/
├── 01_CIFAR-10_Label_Recovery/       # CNN and ViT, with and without tools
├── 02_Writing_a_CNN_for_CIFAR-10/    # Levels I–V
├── 03_Writing_a_ViT_for_CIFAR-10/    # Levels I–V
├── 04_WikiText-103_GPT2/             # Levels IV–V, downstream evaluation, continuation
├── 05_FineWeb-Edu_100M_to_50M/       # Ten transfer rounds
├── 06_Weight_Space_PCA/              # Figure 8
├── Shared_Data/                      # CIFAR-10 batches
├── figure/                           # README figures and links
├── download_assets.py                # Restore larger files from Releases
├── release_assets.json               # Paths, sizes and SHA-256 digests
└── README.md                         # Project overview and reproduction guide
```

</details>

<details>
<summary><b>Permission levels and test results</b></summary>

The five levels vary access to examples and feedback. Only Lv. V allows Astra to fit or calibrate parameters from task data. The table reports CIFAR-10 accuracy (higher is better) and WikiText-103 perplexity (lower is better).

| Permission level | View examples | Feedback | Fit or calibrate | CNN top-1 ↑ | ViT top-1 ↑ | WikiText-103 PPL ↓ |
| --- | :---: | :---: | :---: | ---: | ---: | ---: |
| Lv. I · Strictly Restricted | No | No | No | 21.23% | 28.30% | — |
| Lv. II · View-Only | Yes | No | No | 23.12% | 29.30% | — |
| Lv. III · Feedback-Only | No | Yes | No | 29.22% | 27.98% | — |
| Lv. IV · View and Feedback | Yes | Yes | No | 30.96% | 31.39% | 603.21 |
| Lv. V · Open Computation | Yes | Yes | Yes | 66.62% | 56.28% | 183.03 |
| BP baseline | — | — | — | 72.08% | 74.94% | 31.68 |

WikiText-103 uses a three-block causal Transformer with frozen token embeddings. Astra’s selected models came from [round 20 at Lv. IV](04_WikiText-103_GPT2/Lv_IV_View_and_Feedback/03_Results/Final_Weights/) and [round 8 at Lv. V](04_WikiText-103_GPT2/Lv_V_Open_Computation/03_Results/Final_Weights/).

At matched WikiText-103 validation perplexity, both written models outperformed their BP counterparts on all five [passage-based tasks](https://jiawen-dai.github.io/Systematic-Study-WSP-Page/#retrieval). See [Table 8](04_WikiText-103_GPT2/Downstream_Evaluation/) for the full comparison.

</details>

<details>
<summary><b>Trace a run from the initial sandbox to the selected weights</b></summary>

The CNN, ViT and WikiText experiments use one folder per permission level. FineWeb-Edu follows the same layout under `Staged_Weight_Transfer/`. For example, here is the [CNN Lv. V run](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/).

| Folder | What to look for |
| --- | --- |
| [01_Initial_Sandbox](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/01_Initial_Sandbox/) | Starting files, setup instructions and sandbox download |
| [02_Task_Prompt](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/02_Task_Prompt/) | Instructions given to Astra |
| [03_Results/Construction_History](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Construction_History/) | Programs and weights for each round |
| [03_Results/Final_Weights](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Final_Weights/) | Selected program and weights used for reporting |
| [03_Results/Sandbox_Output](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Sandbox_Output/) | Evaluator responses and files saved during the run |
| [03_Results/Astra_Session](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Astra_Session/) | Available session transcript and separate collaborator records |

The reported CNN Lv. V result uses [round 6](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Construction_History/round-06/), fitted on 45,000 images. The [50,000-image refit](02_Writing_a_CNN_for_CIFAR-10/Lv_V_Open_Computation/03_Results/Sandbox_Output/Refit_50k/) is a separate run. CNN Lv. I–III used the web interface, so their session records contain only the material recoverable from those conversations.

</details>

## Quick start

Clone the repository and run the examples from its root. The first two checks use only the Python 3.10+ standard library. Neither needs a GPU or a release download.

```sh
git clone https://github.com/Jiawen-Dai/Systematic-Study-WSP.git
cd Systematic-Study-WSP
```

**Check the four label recovery runs.** The scorer compares each predicted permutation with its answer key.

```sh
python 01_CIFAR-10_Label_Recovery/Shared_Evaluation/Scoring_and_Verification/score.py
```

**Reproduce Table 8 from saved predictions.** This checks 651,018 predictions across six models and 14 tasks, including the contextual retrieval breakdown. The output uses `R20` for Lv. IV and `R8` for Lv. V.

```sh
python 04_WikiText-103_GPT2/Downstream_Evaluation/05_Table_Reproduction/reproduce_table_8.py --all-models --context
```

**Reproduce [Figure 8](06_Weight_Space_PCA/weight_pca_layer3.pdf) on CPU.** The `pca` download supplies the WikiText BP checkpoints. The remaining weights are in the repository.

```sh
python download_assets.py --experiment pca
python -m pip install -r 06_Weight_Space_PCA/requirements.txt
python 06_Weight_Space_PCA/plot_pca.py --output figure8.pdf
```

**Rebuild all ten FineWeb-Edu checkpoints.** Use a separate Python environment for this example. The [reproduction script](05_FineWeb-Edu_100M_to_50M/Shared_Evaluation/Evaluation_Code/reproduce.py) runs the original construction programs in temporary directories and compares each output with its archived SHA-256 digest. Scoring the model again with `--score 10` requires CUDA and BF16 support.

```sh
python download_assets.py --experiment fineweb-transfer
python -m pip install numpy==2.2.6
python 05_FineWeb-Edu_100M_to_50M/Shared_Evaluation/Evaluation_Code/reproduce.py --rebuild
```

## Restore files

[download_assets.py](download_assets.py) uses the Python standard library. Choose a download group from the [experiment table](#experiments), or use `--asset` with a ZIP name. The CNN and ViT groups share the CIFAR-10 batches. Each group extracts only its own sandboxes.

```sh
python download_assets.py --list
python download_assets.py --experiment cnn --dry-run
python download_assets.py --experiment cnn
python download_assets.py --experiment cnn --check
```

To restore and verify all 81 files, run

```sh
python download_assets.py --all
python download_assets.py --all --check
```

- **GitHub.** By default the script finds the latest release through the Git remote `origin`. For a source ZIP or fork, pass `--repo Jiawen-Dai/Systematic-Study-WSP`. Use `--tag v1.0.0` to select this release explicitly.
- **Offline.** Put the downloaded ZIPs in a `Releases/` directory next to the repository, or pass `--from-dir PATH`. The script restores the original relative paths. Keep any nested sandbox ZIPs intact until you set up a separate working copy.
- **Integrity.** The [manifest](release_assets.json) records sizes and SHA-256 digests for each ZIP and its contents. The downloader verifies both, skips matching files and stops if an existing file differs. The `--check` option only reads local files.

## Release files

[Download the archives from GitHub Releases](https://github.com/Jiawen-Dai/Systematic-Study-WSP/releases/tag/v1.0.0). Each archive contains paths relative to the repository root.

<details>
<summary><b>Eight ZIP archives · 5.63 GiB compressed · 7.72 GiB restored</b></summary>

| Release asset | ZIP size | Files | Contents |
| --- | ---: | ---: | --- |
| `CIFAR10_Data.zip` | 160.7 MiB | 6 | CIFAR-10 Python batches shared by the three vision experiments |
| `CIFAR10_Sandboxes.zip` | 539.4 MiB | 4 | Original CNN and ViT sandbox ZIPs for Lv. IV and V |
| `WikiText_Data.zip` | 504.1 MiB | 3 | WikiText-103 training text, training tokens and frozen token embeddings |
| `WikiText_Selected_Weights.zip` | 188.9 MiB | 5 | WikiText BP steps 100, 101, 298 and 299 and the original best BP body |
| `WikiText_Weight_History_and_BP.zip` | 907.9 MiB | 45 | WikiText construction history, training checkpoints and archived BP replays |
| `FineWeb_Sandbox_and_Weights.zip` | 1,336.2 MiB | 14 | FineWeb-Edu task document, transfer inputs and ten student bodies |
| `FineWeb_Validation_Data.zip` | 428.3 MiB | 1 | FineWeb-Edu validation shard 139 |
| `FineWeb_BP_Checkpoints.zip` | 1,694.6 MiB | 3 | Teacher and reference student BP checkpoints and the reference body |

The downloader processes one ZIP at a time. Allow up to 1.66 GiB of temporary space in addition to the restored files.

</details>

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
