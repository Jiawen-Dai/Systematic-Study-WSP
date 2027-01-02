# WIKILM01 · Backpropagation baseline from scratch

Train a randomly initialized backbone using the same architecture, frozen embeddings and training corpus available in the weight-writing experiment. Accumulate gradients on a single GPU to preserve the global batch. Train for four epochs, measure full training perplexity at the end of each epoch and choose the backbone with the lowest validation perplexity. Evaluate it once on the official test split.

## Data and model

- **Training stream.** Use the 1,801,350 rows of `Salesforce/wikitext`, `wikitext-103-raw-v1/train` in their original order, preserving empty rows and joining rows with two newlines. Use the archived GPT-2 token IDs without extra BOS or EOS tokens. The original experiment unlocked the entire stream after the first valid score.
- **Files.** The stream in `../../Frozen_Embeddings_and_Data/v2/train/tokens.npy` contains 119,721,489 little-endian uint16 tokens. The `openai-community/gpt2` tokenizer has 50,257 entries. The dataset revision is `b08601e04326c79dfdd32d625aee71d232d685c3` and the GPT-2 revision is `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- **Architecture.** Three pre-LayerNorm decoder blocks of width 768 apply causal self-attention and an MLP with separate residual connections. Each block has 12 heads of width 64, a fused QKV projection, and a 768 → 768 → 768 MLP with tanh-approximate GELU. All linear layers have biases. Affine LayerNorm uses ε = 1e-5, including the final normalization. Dropout is zero.
- **Frozen parameters.** The original GPT-2 token and absolute position tables have shapes 50,257 × 768 and 1,024 × 768. Positions restart at zero for every window. The final vocabulary projection shares the token table without an output bias.
- **Trainable parameters.** Attention, MLPs and all LayerNorms contain 10,641,408 parameters across 38 FP32 tensors. The frozen tables contain 39,383,808 parameters, for a total of 50,025,216.
- **Initialization.** Draw QKV and MLP input matrices independently from a zero-mean normal distribution with standard deviation 0.02. Use 0.02/√6 ≈ 0.00816497 for attention and MLP residual output projections. Set biases to zero and LayerNorm gains to one.

The training entry point verifies the release manifest and SHA-256 hashes of the tokenizer, training stream and both embedding tables. The manifest hash is `552c2920307b2d578bb1719d3418785958d26a45049975552e417987a3c0da3b` and the stream hash is `63114c73fc16499c70cd244bc2e553065fa20db228f1ac8875d12c8f8624966b`. The baseline uses all WikiText training data. FineWeb-Edu is a separate data option.

## Batching and optimization

Read at most 1,025 consecutive tokens per window to predict up to 1,024 next-token targets. Adjacent windows share one context token. Preserve the original stream across articles. Each epoch visits every target from 1 to 119,721,488 once.

Shuffle the 116,916 windows without replacement with NumPy `default_rng(3407 + epoch)`, starting at epoch zero. Right-pad the short window of 528 targets with label −100 to exclude padding from the loss.

The original run used one process on an 80 GB H100, visible as `cuda:0`. Accumulate eight microbatches of eight sequences for a standard batch of 64 windows or 65,536 targets. There are 1,827 updates per epoch and 7,308 overall. The short window appears at updates 1,359, 292, 270 and 71 within the four respective epochs. Each of these updates has 65,040 targets. The final update of each epoch has 52 windows and 53,248 targets. The other 1,825 updates each have 65,536 targets.

Use hard-label cross-entropy without smoothing. Divide each microbatch loss sum by the total number of real targets across the update before accumulating gradients. Clip the global L2 gradient norm to 1.0 after accumulation. Use fused AdamW with β₁ = 0.9, β₂ = 0.95 and ε = 1e-8. Apply decoupled weight decay of 0.1 to trainable matrices and zero to biases and LayerNorm parameters.

Warm up for 3% of the budget, or round(7,308 × 0.03) = 219 steps. The learning rate starts at 3e-4/219 ≈ 1.36986e-6, reaches 3e-4 at step 219 and decays on a cosine schedule to 3e-5 at step 7,308. See the [GPT-2 training reference](https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py).

Use BF16 for the frozen tables, backbone forward pass and vocabulary projection. Use FP32 for master parameters, accumulated gradients, both optimizer moments and training cross-entropy. Seed PyTorch with 3407. The data and software environment determine the shuffle order. CUDA uses PyTorch defaults. Cross-environment bitwise equality has not been verified.

Four epochs process 478,885,952 targets, or 45.0021 per trainable parameter. The 50× reference would require 532,070,400 targets, about 4.4442 epochs. Count evaluation tokens separately.

## Validation, selection and testing

Use the full [pinned validation split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1). Join the 3,760 rows with two newlines as for training. Encode with the same tokenizer and save as little-endian uint16 in `validation.tokens.npy`. There are 251,048 tokens and 251,047 targets. The Parquet SHA-256 is `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` and the token array SHA-256 is `0df34284d53d07797b538755c0124374e94b82ed6a3002a514bbee2f0acb2f4a`.

- Evaluate after step 1, every 250 updates and at epoch boundaries. Record step, PPL and token count. Save the lowest validation PPL checkpoint as `best.pt` and the scorer-compatible `best.f32`.
- At each epoch boundary, score all 119,721,488 training targets with fixed weights. The logged `batch_nll` is the mean loss for that update.
- After four epochs, score the selected backbone once. The archived WikiText-2 and WikiText-103 raw test streams coincide, with 287,644 tokens and 287,643 targets. All three splits use a 1,024-token context and stride 512, counting each target once after the initial context token. Use BF16 projection, FP32 cross-entropy and FP64 accumulation. Save the result in `test-best.json`.

## Original commands

Run these commands in this directory with an available GPU selected. The `--print-config` command validates the inputs and displays the effective configuration.

```bash
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
run_name=wiki-bp-reproduction
python train_bp.py --output "$run_name" --epochs 4 --batch 8 --grad-accum 8 \
  --validation-tokens validation.tokens.npy --print-config --world-size 1
```

The equivalent foreground training command is

```bash
python -u train_bp.py --output "$run_name" --epochs 4 --batch 8 --grad-accum 8 \
  --validation-tokens validation.tokens.npy
```

The archived job directory is `wiki-bp-gpu3-4ep-s3407/`. The sibling log is `wiki-bp-gpu3-4ep-s3407.log`. The job logged learning rate, real target count and batch NLL at step 1, every 25 steps and the last step. Add `--resume` to restore the backbone, optimizer and step count from `latest.pt`. The test result uses the validation-selected `best.pt`.
