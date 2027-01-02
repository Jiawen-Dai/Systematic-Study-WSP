# ViT · Lv. V Open Computation · local

Astra · Collaborator

[Main session · assignment](../Astra_Codex_Transcript.md#start-local)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-18 UTC

**19:34:23.057** · Task from [Main session](../Astra_Codex_Transcript.md)

**19:36:11.562** · Activity

- Assessing spatial feature routing

**19:36:11.687** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:36:28.520** · Activity

- Designing feature aggregation
- Deriving filters from covariances

**19:36:39.725** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:37:04.337** · Activity

- Exploring position-orthogonal embeddings
- Designing content basis
- Preserving residual identity

**19:37:04.367** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:37:16.473** · Activity

- Building patch descriptors

**19:37:25.545** · Activity

- Refining feature-bank architecture
- Adding position-aware pooling

**19:37:25.811** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:37:34.698** · Activity

- Developing HOPLS kernel method

<details>
<summary>19:37:34.972 · Collaborator status</summary>

- [Main session](../Astra_Codex_Transcript.md) · running
- [holistic](holistic.md) · running
- local · running
- [supervised](supervised.md) · running

</details>

**19:37:48.416** · Activity

- Comparing feature-selection approaches

**19:37:52.454** · Activity

- Computing latent class priors

**19:37:52.505** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:38:01.228** · Activity

- Setting up pooled regression

**19:38:07.918** · Activity

- Designing constant-norm carrier

**19:38:16.422** · Activity

- Deriving a routing formula
- Stabilizing routing weights

**19:38:16.445** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:38:26.155** · Activity

- Exploring static attention routing

**19:38:30.153** · Activity

- Checking boundary attention routing

**19:38:34.730** · Activity

- Clarifying the specific question

<details>
<summary>19:38:35.880 · Collaborator status</summary>

- [Main session](../Astra_Codex_Transcript.md) · running
- [holistic](holistic.md) · running
- local · running
- [supervised](supervised.md) · running

</details>

<a id="reply-1"></a>

### 19:38:45.483 · Reply 1

Use the fixed positional sinusoids for relative routing: query/key dot products combine cosines of row and column displacement at frequencies 1 and 0.316. Three heads can gather right, lower, and diagonal neighbors into a nearly 8×8 receptive field; reserve the fourth for wider context. Keep content in a subspace orthogonal to the position readers and use a constant bias carrier to stabilize routing across token contrasts.

For the resulting local features, use pooled first- and second-order token statistics to fit a one-shot ridge map to class labels. Leading eigenvectors of the class-specific quadratic forms give supervised GELU directions. When compressing their activations, retain directions predictive of both global and region-weighted summaries, preserving top/bottom and center/border distinctions for later blocks.
