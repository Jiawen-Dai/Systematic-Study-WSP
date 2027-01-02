**Version 10 was selected and sealed with 56.50% validation top‑1 accuracy (2,825/5,000).** It was the best of the ten registered designs.

The selected weights use position-guided attention to gather neighboring patch features, paired GELUs to capture local texture, and regional pooling to combine evidence across the image. The final revision used a closed-form pairwise readout to better separate commonly confused classes. Compared with version 9, it recognized 203 rather than 121 of the 500 validation cats, while improving overall accuracy from 55.68% to 56.50%.

The weights were constructed without gradient training. The official test score is available only to the operator.
