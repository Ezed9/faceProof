# Resolution ablation - T2I AUROC: original vs 256px-matched preprocessing

Saved C4 (CLIP) / C1 (ResNet) probes vs held-out reals. Chance = 0.50.

| generator | n_fake | C4_orig | C4_matched | C1_orig | C1_matched |
| --- | --- | --- | --- | --- | --- |
| DALLE3 | 1123 | 0.3432 | 0.3345 | 0.182 | 0.1919 |
| FLUX1_schnell | 3000 | 0.4109 | 0.3791 | 0.2726 | 0.2832 |
| SDXL | 3000 | 0.3104 | 0.2892 | 0.3037 | 0.3097 |

**Reading:** matched AUROC still << 0.50 => below-chance collapse is NOT a resolution artifact (survives the control). Matched AUROC rising to ~0.50+ => resolution asymmetry contributed to the collapse.
