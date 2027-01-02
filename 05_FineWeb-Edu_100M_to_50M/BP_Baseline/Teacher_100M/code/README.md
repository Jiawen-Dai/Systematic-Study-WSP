# Transformer-Text_100

Created on 2026-10-31 from the `Transformer-Text_440` training template.
The directory suffix names the parameter tier. The exact default count is **104,215,040**
(approximately **104.215M**), including the tied embedding.
The new copy changes defaults, launcher labels and documentation; it retains the
source model computation, initialization, optimizer, data and training loops.

## Current defaults

| Setting | Value |
|---|---|
| Model width / layers / heads | 512 / 12 / 8; head dimension 64 |
| SwiGLU hidden width | 1408 = 2.75 × model width |
| Model | Pre-RMSNorm, RoPE, SwiGLU, bias-free Linear layers |
| Vocabulary / tied embedding | Llama-3.1, 128256 / true |
| Sequence length | 2048 |
| Training / warmup | 10,000,000,000 / 100,000,000 tokens |
| Learning rate / minimum | 3e-4 / 3e-5, cosine schedule |
| AdamW betas / weight decay / clip norm | (0.9, 0.95) / 0.005 / 1.0 |
| AMP / compile / TF32 / seed | BF16 / true / true / 137 |
| Direct CLI microbatch / accumulation | 8 / 4 |
| Slurm main launcher | 1 node × 4 GPUs; microbatch 8 × accumulation 4 = GB128 |
| Validation | Per-device batch 4, global cap 256 sequences, every 0.5B tokens |
| Checkpoint interval | Every 1B tokens; inherited latest/best and history behavior |

The standard 220/100/50 family uses 16/12/8 layers, widths 768/512/320,
Attractor FFN multiplier 1.25 and Transformer FFN multiplier 2.75.
Changing the tokenizer does not change this preset's model dimensions.

## Training inputs

Run commands from this code directory. Paths saved in the archived training arguments use this working directory. Set `WSP_FINEWEB_DATA` to a local copy of the Llama 3.1 FineWeb-Edu dataset containing `meta.json`, training shards 0–138 and validation shard 139. Use relative shard paths within that directory when relocating data. The release contains the original validation shard under `../../../Validation_Data/shards/`. The training shards and metadata are external inputs.

## Slurm launch

Activate the training environment, then submit from this project's root:

```bash
cd .
python scripts/check_env.py --check-data
sbatch scripts/Transformer.sh
```

The script launches `srun` itself. Trailing training flags override its defaults.
Runs use a fresh `runs/Transformer_100M_GB128_job...` directory unless
`TRANSFORMER_RUN_DIR` is set explicitly. The data directory is
`data/fineweb_edu_llama31`.

For an existing single-node four-GPU allocation, `bash run_4gpu.sh` uses
microbatch 8 and accumulation 4 to retain GB128. `run_25b.sh` is a compatibility
alias to that helper; its filename no longer determines the token budget.
Direct `train.py` invocation needs `--run-dir` and uses GB=`8 × world_size × 4`
when neither batch option is supplied.

## Checkpoints and checks

Each new checkpoint serializes the complete configuration. A checkpoint from a
different model size cannot resume this preset. `TransformerConfig.from_dict`
retains the source's sparse-checkpoint interpretation: absent d_model/layers/
heads/d_ff resolve to 1024/24/16/2816, and absent linear_bias resolves to true.
Those fallbacks apply to loading older configuration dictionaries, not new runs.

```bash
python compare_parameter_counts.py
python -m unittest discover -s tests -p 'test_*.py'
```

`tests/test_transformer.py` also contains pytest-style model tests. Use the recorded metrics and checkpoints for the training results.
