**Checkpoint submitted and sealed.** The closure receipt confirms round 1 was selected.

The design uses hand-written color and edge filters, spatial attention to compare regions, and class-specific rules that combine shape, texture, and background cues. The checkpoint passed the clean build and static checks for all 42 tensors.

**Registered prediction:** Zeroing `blocks.2.proj.weight[27,28]` should decrease the mean ship logit on true ships because it removes lower-image blue evidence associated with water.

No inference was run, and no top-1 accuracy was reported.
