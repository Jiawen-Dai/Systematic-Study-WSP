Round 10 was selected and the experiment is sealed. It classified **110 of 320 hidden practice images correctly (34.375% top-1 accuracy)**, with mean cross-entropy of **1.934061 nats per image**.

The hand-written weights use patch filters to measure color and directional texture. Attention compares horizontal strips, mirrored locations, and salient regions with their surroundings. The final readout combines those measurements into class scores. Ships (21/32), airplanes (19/32), and trucks (17/32) were the strongest classes. This was the practice evaluation; no test-set accuracy was measured.
