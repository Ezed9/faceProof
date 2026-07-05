# Hardening checks — results

## 1. DCT leakage, held-out real vs T2I (5-fold CV accuracy; pass = near 0.5, warn > 0.80)
- real vs DALLE3: **0.761**
- real vs FLUX1_schnell: **0.858**
- real vs SDXL: **0.738**

## 2. Bootstrap 95% CIs on T2I cells (2000 resamples, seed 13)
| condition | generator | AUROC | 95% CI | verdict |
|---|---|---|---|---|
| c4_clip | DALLE3 | 0.3432 | [0.3206, 0.3667] | below chance |
| c1_resnet | DALLE3 | 0.182 | [0.1636, 0.2003] | below chance |
| c4_clip | FLUX1_schnell | 0.4109 | [0.3917, 0.4319] | below chance |
| c1_resnet | FLUX1_schnell | 0.2726 | [0.2547, 0.2915] | below chance |
| c4_clip | SDXL | 0.3104 | [0.2915, 0.3301] | below chance |
| c1_resnet | SDXL | 0.3037 | [0.2851, 0.3228] | below chance |
| c2_resnet_finetune | DALLE3 | 0.17 | [0.152, 0.1876] | below chance |

## 3. CLIP temperature (val-fit, saved to models/probes/c4_clip_temperature.json)
- T = **1.6832** (val ECE 0.013 -> 0.0063)
