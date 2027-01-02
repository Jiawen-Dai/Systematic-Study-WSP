# ViT · Lv. V Open Computation · supervised

Astra · Collaborator

[Main session · assignment](../Astra_Codex_Transcript.md#start-supervised)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-18 UTC

**19:34:23.115** · Task from [Main session](../Astra_Codex_Transcript.md)

**19:36:15.221** · Activity

- Deriving noniterative filters
- Deriving supervised filters

**19:36:19.199** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:36:34.865** · Activity

- Evaluating feature designs
- Fitting fc2 projections

**19:36:34.914** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:36:55.917** · Activity

- Designing higher-stage operator
- Selecting closed-form features

<details>
<summary>19:36:56.022 · Collaborator status</summary>

- [Main session](../Astra_Codex_Transcript.md) · running
- [holistic](holistic.md) · running
- [local](local.md) · running
- supervised · running

</details>

**19:37:24.735** · Activity

- Implementing tensor decomposition
- Building centered Gram matrices
- Tuning GELU residuals

**19:37:35.656** · Activity

- Designing discriminant readout
- Preparing final block3

**19:37:37.758** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:38:00.978** · Activity

- Designing content-sensitive attention
- Designing rank-8 attention
- Designing block3 input

**19:38:01.000** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:38:09.680** · Activity

- Planning async time tracking

<details>
<summary>19:38:09.886 · Collaborator status</summary>

- [Main session](../Astra_Codex_Transcript.md) · running
- [holistic](holistic.md) · running
- [local](local.md) · running
- supervised · running

</details>

**19:38:34.265** · Activity

- Considering kernel distillation methods
- Constructing semantic targets
- Checking decomposition replay

**19:38:51.832** · Activity

- Exploring thresholded kernels
- Analyzing GELU cubic mapping
- Building ridge pairwise classifiers

**19:38:58.582** · Activity

- Sending pairwise features

**19:38:58.637** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:39:06.245** · Activity

- Waiting for root

**19:39:06.266** · Wait for collaborators · 360000 ms timeout

**19:43:53.715** · Wait completed

**19:43:53.717** · Task from [Main session](../Astra_Codex_Transcript.md)

**19:44:10.409** · Activity

- Assessing teacher design options
- Checking baseline design

**19:44:10.478** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:44:33.737** · Activity

- Building teacher architecture
- Designing gradient units
- Fitting filters to directions

**19:44:49.263** · Activity

- Preparing teacher activation strata
- Preparing teacher patch embeddings
- Constructing local teacher targets

**19:44:54.079** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:45:20.949** · Activity

- Assessing Coates-like features
- Designing mirrored filters
- Exploring teacher-guided patch embeddings

**19:45:40.929** · Activity

- Designing spatial attention maps
- Computing spatial modes
- Fitting keys from descriptors

**19:45:40.967** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:45:47.791** · Activity

- Waiting for root reply

**19:45:47.836** · Wait for collaborators · 60000 ms timeout

**19:46:47.849** · Wait timed out

**19:47:09.729** · Activity

- Deriving closed-form distillation
- Evaluating weighted template sampling
- Sending DPP sampling proposal

**19:47:11.504** · Message to [Main session](../Astra_Codex_Transcript.md)

**19:47:23.817** · Activity

- Awaiting further input

<a id="reply-1"></a>

### 19:47:23.892 · Reply 1

I recommended distilling **local class evidence**, not just image-level soft labels: fit one spatial-pyramid ridge classifier over a wide bank of whitened patch and neighborhood features, then use its regional coefficients to construct dense targets for the transformer's hidden channels. This gives the second block supervision about *which local patterns matter where*, information absent from a global label. A simpler alternative is one-shot importance sampling of nonlinear patch templates using their regional ridge coefficients. Neither approach was tested, so a five-point gain is uncertain.
