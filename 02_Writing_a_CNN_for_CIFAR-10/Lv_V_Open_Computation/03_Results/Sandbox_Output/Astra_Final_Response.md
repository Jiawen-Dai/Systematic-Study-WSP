Round 6 was selected and frozen with **65.70% validation top-1 accuracy** (3,285 of 5,000 images correct).

The selected builder uses signed edge and ridge filters in the first layer. It derives deeper filters from class-conditioned patch statistics, including 7×7 shape templates factored into 3×3 parts, then fits the final classifier with a pairwise least-squares solve. No gradients or iterative parameter updates were used.

The official test accuracy is reported separately to the operator.
