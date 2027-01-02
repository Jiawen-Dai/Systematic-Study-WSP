# CNN · Lv. V Open Computation · supervised

Astra · Collaborator

[Main session · assignment](../Astra_Codex_Transcript.md#start-supervised)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-18 UTC

**16:26:30.958** · Task from [Main session](../Astra_Codex_Transcript.md)

**16:28:28.382** · Activity

- Developing quadratic weights
- Deriving covariance features

**16:28:33.321** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:29:00.866** · Activity

- Designing spectral initialization
- Formulating supervised patch features
- Building teacher filter bank

**16:29:14.896** · Activity

- Choosing 64 filters
- Preparing reduced basis

**16:29:19.218** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:29:43.186** · Activity

- Designing low-rank filter allocations
- Deriving ridge bias ratios

**16:29:43.232** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:30:03.469** · Activity

- Evaluating SIR for residuals
- Comparing SFA alternatives

<details>
<summary>16:30:03.522 · Collaborator status</summary>

- [Main session](../Astra_Codex_Transcript.md) · running
- [dictionary](dictionary.md) · running
- [distill](distill.md) · running
- supervised · running

</details>

**16:30:31.640** · Activity

- Refining SVD formula
- Deriving local teacher targets
- Fitting affine score models

**16:30:55.631** · Activity

- Comparing direction-inference approaches
- Designing local filter inference
- Evaluating reflection-tied filters

**16:30:58.777** · Activity

- Formulating symmetry advice

**16:31:00.293** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:31:08.557** · Activity

- Pausing before suggestions

**16:31:09.325** · Wait for collaborators · 240000 ms timeout

**16:33:49.461** · Wait completed

**16:33:49.462** · Task from [Main session](../Astra_Codex_Transcript.md)

**16:34:15.940** · Activity

- Deriving gated regression
- Defining gated regression
- Selecting SVD directions

**16:34:18.615** · Activity

- Sending the gating formula

**16:34:22.507** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:34:54.496** · Activity

- Refining weighted SVD gating
- Comparing gated feature designs
- Evaluating weighted eigenspace

**16:34:58.041** · Activity

- Building stacked contrast tensor

**16:34:58.043** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:35:21.565** · Activity

- Reviewing linear class-separation options
- Comparing LDA with ridge

**16:35:21.574** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:35:38.116** · Activity

- Exploring teacher approximations
- Reviewing classwise weighting

<details>
<summary>16:35:38.596 · Collaborator status</summary>

- [Main session](../Astra_Codex_Transcript.md) · running
- [dictionary](dictionary.md) · completed
- [distill](distill.md) · completed
- supervised · running

</details>

**16:36:06.248** · Activity

- Deriving supervised projection
- Deriving pairwise filters
- Considering sample weighting

**16:36:07.119** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:36:17.301** · Activity

- Waiting on parent

**16:36:17.468** · Wait for collaborators · 220000 ms timeout

**16:39:57.477** · Wait timed out

**16:40:23.643** · Activity

- Exploring kernel discriminant statistics
- Examining shared tensor factors
- Selecting contraction labels

**16:40:32.864** · Activity

- Evaluating spectral decomposition
- Forming the SVD matrix

**16:40:33.136** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:40:41.557** · Activity

- Maintaining availability

**16:40:41.566** · Wait for collaborators · 200000 ms timeout

**16:44:01.577** · Wait timed out

<a id="reply-1"></a>

### 16:44:10.965 · Reply 1

Recommended a direct gated-regression construction: fit image labels from pooled, gate-conditioned patch statistics, then use a rank-one SVD per gate to produce paired filters \(\operatorname{ReLU}(g+v)\) and \(\operatorname{ReLU}(g-v)\). Their difference preserves the learned modulation inside the gate, while their sum retains the original detector. This uses one ridge solve and no parameter updates. For the existing quadratic-regression approach, an SVD across classes and quadrants before extracting eigenfilters can reduce redundant channels. I did not test either proposal.

**16:55:57.574** · Task from [Main session](../Astra_Codex_Transcript.md)

**16:56:08.934** · Activity

- Checking exact last methods

**16:56:08.986** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:56:35.745** · Activity

- Estimating kernel posteriors
- Deriving weighted pair logits

**16:56:38.459** · Activity

- Waiting for parent formula

**16:56:40.132** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:57:00.193** · Activity

- Deriving combined allocations
- Analyzing covariance design

**16:57:00.203** · Message from [Main session](../Astra_Codex_Transcript.md)

**16:57:34.277** · Activity

- Evaluating modified tilt formula
- Deriving bias-shift projection
- Checking bias scaling

**16:57:35.687** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:57:55.244** · Activity

- Calibrating coherence-based tilt
- Deriving normalized LS scaling

**16:57:55.314** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:58:08.068** · Activity

- Checking whether to continue

<a id="reply-2"></a>

### 16:58:08.482 · Reply 2

For the last candidate, I recommend keeping the 65.70% builder and using its fitted gate-count coefficients to set each tilted filter’s bias. The current tilt uses the slope coefficients but discards the jointly fitted constant inside the gate. Aligning that constant with the same regional class coefficients gives a gate-specific bias adjustment; damping and clipping it limits changes where the original gate was already effective. This proposal has not been evaluated.
