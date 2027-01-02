# FineWeb-Edu staged transfer · theory

Astra · FineWeb-Edu

[Main session · assignment](../Astra_Codex_Transcript.md#start-theory)

Times are UTC. Grouped activity titles share the event timestamp. Local paths and identifiers are redacted. For encrypted messages, only the sender or recipient is shown.

## 2026-11-29 UTC

**18:58:18.756** · Task from [Main session](../Astra_Codex_Transcript.md)

**19:00:18.623** · Activity

- Checking embedding correlations
- Calibrating projection factors
- Separating input/output maps

<a id="reply-1"></a>

### 19:00:30.469 · Reply 1

For round 2, fit a rectangular orthogonal Procrustes map \(P\) from corresponding embedding rows. With \(E_t^\top E_s=U\Sigma V^\top\), use \(P=UV^\top\) of shape \(512\times320\). Fold each teacher RMSNorm into the input columns of its following projections before applying \(P\). This preserves channel-specific gains that a rotated diagonal norm would lose. Keep each selected head’s 64 RoPE coordinates intact and use matching output columns. Keep SwiGLU gate rows, up rows, and down columns together.

For later rounds, several revisions have distinct hypotheses worth testing against aggregate feedback.

- **Alignment quality.** Center each embedding table over the alignment rows before fitting the rotation. A common vocabulary-wide offset can otherwise dominate one singular direction. A separate revision can fit using ordinary low-ID vocabulary rows to emphasize lexical features. Both constructions depend only on the supplied embedding tables.
- **Head and neuron retention.** Rank each SwiGLU unit by the product of its projected gate-row, up-row, and down-column norms. Rank heads by projected value and output norms, preserving the matched Q/K rows. This estimates how much weight survives conversion into the narrower residual space.
- **Scale.** A semi-orthogonal compression retains \(320/512\) of isotropic input energy. Multiplying projected input weights by \(\sqrt{512/320}\) is a principled test if the first transfer underuses the learned branches. Test output-branch scaling separately because importance selection may already compensate for discarded units.
- **Depth.** Preserve the first and last teacher blocks. Where two adjacent teacher blocks are represented by one student block, try allocating some complete heads and FFN units from each teacher block. This retains additional learned features at the cost of their original sequential ordering.
- **Final norm.** For a fixed residual rotation, the diagonal of \(P^\top\operatorname{diag}(g_t)P\) gives a static approximation to the teacher’s final RMSNorm gain. A separate scalar revision can account for the embedding tables’ differing scales and the smaller output width.

**19:15:26.627** · Task from [Main session](../Astra_Codex_Transcript.md)

**19:15:50.648** · Activity

- Constructing Gram matrices
- Fitting endpoint transform
- Building cross-embedding maps

**19:16:06.395** · Activity

- Designing subspace bridge

<a id="reply-2"></a>

### 19:16:18.062 · Reply 2

I’d test a **single shared residual subspace chosen from teacher writer–reader interactions**, then rotate that subspace to match the frozen student vocabulary. The distinction matters because \(P^\top P=I_{320}\) for *any* rectangular Procrustes map. Its rotation can align the vocabulary, but its column space determines which signals survive every teacher residual connection.

1. Build two \(512\times512\) Gramians. For writers use \(C=\sum_A AA^\top/\|A\|_F^2\), where \(A\) runs over attention output and FFN down matrices. For readers use \(G=\sum_B B^\top B/\|B\|_F^2\), where \(B\) runs over Q, K, V, gate and up matrices with their preceding RMSNorm gains folded into the input columns. Average within projection families so the number of named matrices does not set the relative weight. Include \(E_t^\top\) as an endpoint writer and \(E_t\operatorname{diag}(g_{\rm final})\) as an endpoint reader, each as its own family.
2. Compute the top 320 eigenvectors \(V\) of \(C^{1/2}GC^{1/2}\). Take \(Q=\operatorname{qr}(C^{1/2}V)\). These directions favor signals that teacher branches both write and subsequently read. QR gives an orthonormal basis suitable for reuse at every residual skip. A small isotropic ridge on both Gramians avoids sensitivity to weak directions.
3. Fit only the orientation within \(Q\). Compute \(U\Sigma V_s^\top=\operatorname{svd}(Q^\top E_t^\top E_s)\), then set \(P=QUV_s^\top\). Apply the existing round-2 head, neuron, depth and gain choices unchanged so the evaluator tests the subspace choice.
4. If sacrificing embedding alignment appears costly, test a compromise using the top eigenspace of \(\tfrac12 QQ^\top+\tfrac12 P_2P_2^\top\), where \(P_2\) is the round-2 alignment. Refit the within-subspace orientation as above.

The rationale is the static error \(\sum_{A,B}\|B(I-\Pi)A\|_F^2\), which measures connections lost between parameter matrices under a rank-320 residual projection. Balanced truncation targets this quantity with an oblique projector. The orthonormalization in step 2 trades exact oblique reconstruction for preservation of Euclidean residual geometry. The entire calculation uses parameter products and embedding cross-covariance. It requires no activations or example inputs.
