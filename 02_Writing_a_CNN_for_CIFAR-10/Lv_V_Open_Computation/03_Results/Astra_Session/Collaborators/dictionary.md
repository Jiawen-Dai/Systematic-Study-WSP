# CNN · Lv. V Open Computation · dictionary

Astra · Collaborator

[Main session · assignment](../Astra_Codex_Transcript.md#start-dictionary)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-18 UTC

**16:26:31.365** · Task from [Main session](../Astra_Codex_Transcript.md)

**16:28:30.552** · Activity

- Designing stage-one filters
- Selecting stage-one filters

**16:28:32.774** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:29:01.762** · Activity

- Refining first-layer filters
- Exploring one-pass layer method
- Refining orientation filters

**16:29:12.428** · Activity

- Designing symmetric filters

**16:29:12.432** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:29:35.517** · Activity

- Refining early-stage features
- Deriving color filters

**16:29:35.525** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:30:06.054** · Activity

- Exploring patch whitening
- Projecting patches with SVD
- Exploring wavelet templates

**16:30:21.320** · Activity

- Tuning detector thresholds
- Deriving analytic thresholds

<a id="reply-1"></a>

### 16:30:21.819 · Reply 1

Recommend a first layer with signed luminance derivatives at four orientations, signed center–surround responses, and three signed color/intensity channels. It captures edge direction, local contrast, and color before pooling, and horizontal reflection permutes its channels exactly. A texture-focused alternative is to pass smoothed RGB linearly and use the three freed channels for oriented ridge detectors. Both constructions are deterministic and leave later filters available for supervised fitting.

**16:39:44.458** · Task from [Main session](../Astra_Codex_Transcript.md)

**16:39:55.925** · Activity

- Inferring parent conversation basis

**16:39:55.963** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:40:22.141** · Activity

- Preparing local patch labels
- Building teacher feature bank
- Approximating ReLU features

**16:40:22.145** · Message from [Main session](../Astra_Codex_Transcript.md)

**16:40:51.117** · Activity

- Testing color edge filters
- Optimizing chromatic edge filters
- Computing whitened discriminants

**16:41:03.077** · Activity

- Regularizing whitening covariance
- Computing prototype covariance maps

**16:41:05.675** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:41:28.138** · Activity

- Deriving supervised filter moments
- Formulating shared diagonalizer

**16:41:31.477** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:42:01.058** · Activity

- Exploring color detectors
- Refining gradient thresholds
- Deriving supervised patch filters

**16:42:17.020** · Activity

- Computing whitened patch filters
- Defining patch targets

**16:42:26.825** · Activity

- Checking final result scope

**16:42:26.932** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:42:45.034** · Activity

- Assessing tetrahedral folding
- Assessing wavelet magnitude design

**16:42:47.841** · Message to [Main session](../Astra_Codex_Transcript.md)

**16:42:55.539** · Activity

- Waiting for further request

<a id="reply-2"></a>

### 16:42:56.155 · Reply 2

I recommend preserving the successful luminance edge anchors while adapting their RGB and curvature components with subclass-conditional patch statistics. This changes what each detector recognizes without risking collapse onto several redundant color directions. A separate, interpretable alternative is a phase-balanced bank: three affine color channels, twelve signed odd/even filters at three orientations, and one center–surround filter. It specifically tests whether weak animal recognition reflects missing fine ridge texture. Neither change has been validated.
