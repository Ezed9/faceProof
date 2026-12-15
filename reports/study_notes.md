# FaceProof — Study Notes (beginner-friendly, defend-every-line edition)

> Read this top to bottom once, then drill the **cheat sheet** (§9) and **top-5 answers** (§8).
> Companion doc: [`defense_qa.md`](defense_qa.md) has all 19 cross-questions with full answers.

---

## 1. The whole project in three sentences

1. We tested whether AI-face detectors that work in the lab keep working when the **generator
   changes** — because a real attacker uses the newest generator, not the one you trained on.
2. A frozen-CLIP detector generalized well to a *near* generator (Stable Diffusion 2022, AUROC 0.92),
   reproducing Ojha et al. 2023 — but **every detector we built collapsed below chance** on modern
   text-to-image faces (SDXL/Flux/DALL·E 3, AUROC 0.17–0.48), rating fakes as *more real than real*.
3. Worse for security: the detectors stay **confident** while failing (calibration error jumps
   0.02 → 0.24), so at a biometric enrollment gate they would wave modern fakes through *silently*.

**What this project is:** a *directional reproduction* of Ojha et al. 2023 on faces + a reliability
audit (robustness + calibration). **What it is NOT:** a novel architecture, an exact reproduction of
anyone's numbers, or a state-of-the-art claim. Say this scope sentence proudly, first, always.

---

## 2. The security story (why a cybersecurity project)

**Threat:** *synthetic-identity injection* — an attacker enrolls an AI-generated face into a
biometric system (bank KYC, ID issuance). Now a person who doesn't exist has a credential.

**Defense idea:** screen every enrollment photo with an AI-face detector.

**Why accuracy isn't enough (the project's core insight):**
- **Generalization**: the attacker picks the generator; the defender trained on last year's.
- **Calibration**: a detector that is *confidently wrong* fails silently — the score says "definitely
  real, 97%", so no human ever reviews it. An *uncertain* detector (score ≈ 0.5) at least flags for
  review. That's why we measure ECE, not just AUROC.

---

## 3. The four detectors (know them cold)

| ID | What it is | One-line intuition |
|----|-----------|--------------------|
| **C4** | Frozen **CLIP ViT-L/14** features (768 numbers/image) + logistic regression | "Ask a general-purpose vision model what it sees, draw one line through its feature space." **The star.** |
| **C1** | Frozen **ImageNet ResNet-50** features (2048 numbers/image) + logistic regression | Same recipe, weaker features — the baseline CLIP must beat (that's H1). |
| **C2** | ResNet-50 **fine-tuned end-to-end** on our real-vs-StyleGAN data | "What if we let the whole network learn the task?" (extension) |
| **C3** | **DCT log-spectrum + linear SVM** | Frequency fingerprints only — no semantics at all (Frank et al. 2020). (extension) |

**"Frozen" means:** we never update the backbone's weights. We run each image through CLIP/ResNet
*once*, save the feature vector to disk ("caching"), and train only a tiny logistic-regression on
top. Training the probe takes seconds on CPU. This is why the whole project ran on free Colab.

**Why frozen CLIP should win (Ojha's argument):** if you train a CNN end-to-end on
real-vs-StyleGAN, it becomes *asymmetrically tuned* — it learns "StyleGAN's specific artifacts = fake"
and treats everything else as "real" (real is the catch-all bin). A frozen CLIP space wasn't trained
for this task at all, so its features aren't biased toward one generator's quirks — a simple line in
that space separates real from fake more *generally*.

---

## 4. The data (and the two traps we defused)

| Role | Dataset | Generator | Era |
|------|---------|-----------|-----|
| Reals + training fakes | "140k real and fake faces" | FFHQ (real) + StyleGAN | GAN, 2019 |
| Unseen test, *near* | SFHQ Part 2 | Stable Diffusion v1.4 | diffusion, 2022 |
| Unseen test, *far* | SFHQ-T2I | SDXL / Flux / DALL·E 3 | text-to-image, 2023–24 |

**Trap 1 — compression/resolution shortcut.** If reals are JPEGs and fakes are PNGs (or different
sizes), a detector can "cheat" by reading file-format fingerprints instead of faces. **Fix:** every
image — real or fake — goes through the identical pipeline: center-crop → 224×224 → re-encode as
JPEG quality 90 (`src/preprocessing.py`). This is **compression matching**.

**Trap 2 — how do you *know* the fix worked?** The **leakage gate** (`src/leakage_check.py`): train
a deliberately dumb classifier (2D-DCT log-spectrum → linear SVM — pure frequency statistics, zero
semantics) on real vs StyleGAN crops. If even that separates the classes, preprocessing is leaking.
Ours scored **near chance** → gate passed → later results are about faces, not file formats.

**Splits** (`src/data.py`): train / val / test_indist (held-out StyleGAN+real) / test (unseen
generators **only** — they never, ever appear in training). Same seed (13) everywhere so every
notebook rebuilds identical splits.

---

## 5. Every metric, explained like you're new (because you were)

**AUROC** (Area Under the ROC Curve) — *the* ranking metric.
- Intuition: pick a random fake and a random real; AUROC = probability the detector scores the fake
  higher (more "fake") than the real.
- **1.0** = perfect ranking. **0.5** = coin flip (no signal). **Below 0.5 = the ranking is
  INVERTED** — the detector systematically scores fakes as *more real than reals*. This is not noise,
  it's structure. Our T2I result (0.17–0.41) means an attacker's fake looks *safer* to the detector
  than a genuine user. Memorize this distinction: below-chance ≠ near-chance.

**EER** (Equal Error Rate) — the operating point where false-accept rate = false-reject rate.
Biometrics people love it; it's one threshold choice on the ROC curve. Lower is better.

**ECE** (Expected Calibration Error) — "when the model says 80%, is it right 80% of the time?"
- Bin predictions by confidence (15 bins), compare each bin's mean predicted P(synthetic) to the
  actual fraction synthetic in that bin, take the weighted average gap. 0 = perfectly calibrated.
- Ours: CLIP 0.020 in-distribution (superb) → **0.239** on unseen SD (~12× worse) *while AUROC stays
  0.9*. Translation: it still ranks okay but its confidence is now a lie.
- **Gotcha we handled:** ECE depends on class balance. The cross-gen set was ~85% fake, which
  inflated raw ECE to 0.39; we recomputed on balanced 50/50 groups (0.24) and disclosed both.

**Reliability diagram** — the picture version of ECE: predicted probability (x) vs actual fraction
positive (y). On the diagonal = calibrated. Our SD curve sits far off-diagonal at the low end:
predictions near 0 ("definitely real") were ~27% synthetic.

**Temperature scaling** (`src/calibration.py`) — divide the logit by a single learned scalar T > 1
to soften over-confidence; fit T on validation data by minimizing NLL. Two facts to recite:
1. It's **monotonic** → cannot change ranking → AUROC/EER unchanged. Only confidence moves.
2. It's fit **in-distribution** → known to fail under distribution shift — and ours did exactly that
   for CLIP (cross-gen ECE 0.239 → 0.226, i.e. barely). For ResNet it helped (0.203 → 0.053) because
   ResNet was *uniformly* over-confident (T ≈ 7.9 = "divide its confidence by ~8"), whereas CLIP's
   miscalibration under shift isn't a uniform-rescaling kind of wrong.
   Our demo uses the in-dist T = **1.6832** and says so honestly.

**Bootstrap 95% CI** (`src/metrics.py`) — resample the test images 2000× with replacement, recompute
AUROC each time, take the 2.5th–97.5th percentile. It answers: "how much could this number wobble
from evaluation sampling alone?" **Two different uncertainties, don't conflate them** (a reviewer
tried): the bootstrap CI = eval-sampling noise *within one trained model*; the ±std over seeds
[13, 37, 71] = training-run-to-run variance. We report both for H1 and say which is which.

---

## 6. The results, number by number (the story you tell)

### Act 1 — it works, and CLIP wins (H1 ✅, the reproduction)
- In-distribution: C4 CLIP **0.997**, C1 ResNet 0.876 (seed 13).
- Unseen SD v1.4: **C4 0.920 ± 0.015 vs C1 0.836 ± 0.021** (3 seeds) — bootstrap 95% CIs
  **[0.897, 0.915] vs [0.818, 0.848] — disjoint** (CLIP's floor beats ResNet's ceiling) →
  statistically supported, not just directional. This reproduces Ojha 2023 on faces.
- Why report cross-gen AUROC and not the "gap"? A weak baseline shows a small gap and looks
  deceptively robust — the gap conflates in-dist strength. (Good methods answer; know it.)

### Act 2 — the collapse (the headline)
Master table (seed 13), chance = 0.50:

| | In-dist | SD v1.4 | SDXL | Flux | DALL·E 3 |
|---|---|---|---|---|---|
| C4 CLIP | 0.997 | 0.907 | **0.310** | **0.411** | **0.343** |
| C1 ResNet | 0.876 | 0.834 | **0.304** | **0.273** | **0.182** |
| C2 fine-tuned | 0.996 | 0.942 | 0.484 | **0.322** | **0.170** |
| C3 DCT+SVM | 0.704 | 0.630 | ~0.35–0.37 | ~0.35–0.37 | ~0.35–0.37 |

- **All four detector designs, all three modern T2I generators, below 0.5.** Now **CI-backed**:
  every tested cell's 95% CI sits entirely below 0.44 (e.g. C2/DALL·E 0.170 [0.152, 0.188]).
  The one borderline cell (C2 SDXL 0.484) we honestly call "at chance."
- The smoking gun for *inversion* (not absence of signal): CLIP's mean P(synthetic) = 0.031 on
  reals vs **0.014 on SDXL fakes** — the fakes score as MORE real. C2 on DALL·E 3: mean
  P(synthetic) ≈ **0.000** — ~100% sure the fakes are real.
- Same probes, same reals, same preprocessing scored 0.907 on SD → the collapse is
  **generator-driven** (2022 diffusion detectable, 2023–24 T2I not).
- **Fine-tuning does not rescue it** (C2 collapses too — but note precisely: C2 was fine-tuned on
  StyleGAN-era data only; Ricker et al. 2022 show retraining *on* diffusion works — so the claim is
  "fine-tuning on the *seen* family doesn't save you on the *unseen* family," never "T2I is
  undetectable").

### Act 3 — robustness (H2 ✅)
JPEG sweep q = 90→10: graceful decline to ~q30, **cliff at q ≤ 10**. CLIP more robust than ResNet at
every level; at q10, roles invert (CLIP cross-gen ~0.82 > ResNet in-dist ~0.69). Only JPEG was run
(resize/blur/noise are coded, not reported). Single-seed, tail is noisy — say so.

### Act 4 — calibration (H3 ✅, the security punchline)
ECE (balanced groups): CLIP 0.020 → 0.239 under shift while AUROC stays ≈ 0.9; temperature scaling
fixes in-dist (→ 0.009) but NOT cross-gen for CLIP (→ 0.226). A control that *looks* trustworthy in
the lab silently fails on the attacker's distribution. This is the sentence that makes it a
cybersecurity project.

### Act 5 — the controls (what makes it defensible)
- **Resolution ablation** (`notebooks/ablation_resolution.ipynb`): reals originate ~256px, T2I fakes
  ~1024px — could the collapse be a resolution artifact? Forced T2I fakes through a 256px
  intermediate to match; **collapse survived** (e.g. C4 SDXL 0.310 → 0.289). Resolution ruled out.
- **T2I leakage probe** (hardening run): DCT+SVM fit *on* each real-vs-T2I pair gets 0.74–0.86
  accuracy (Flux 0.858, above our 0.80 gate). Careful reading — this probe, fit on the pair itself,
  detects ANY difference *including genuine generator fingerprints*, so it's not automatically
  leakage; it proves in-domain signal EXISTS (Ricker's point in miniature) that our StyleGAN-trained
  detectors fail to *transfer* to. Flux's residual-pipeline caveat is disclosed. And the detectors
  score below chance → they're demonstrably NOT exploiting that signal.
- **Content confound — disclosed, untested** (the honest gap): FFHQ reals are candid Flickr photos;
  T2I fakes are prompt-generated (idealized, well-lit, symmetric). Some of the inversion could be
  content statistics, not generator fingerprints. We say so plainly — see §8, question 2.

---

## 7. The codebase map (what each file does, one line each)

```
configs/            data.yaml (paths, 224/JPEG-90, splits, seed 13), model.yaml (CLIP ViT-L-14/
                    openai, ResNet IMAGENET1K_V2, probe C=1.0), experiment.yaml (seeds, sweeps)
src/preprocessing.py  center-crop/MTCNN → 224 → JPEG-90 re-encode (compression matching)
src/data.py           manifest (path,label,generator,split) + leakage-safe splits
src/leakage_check.py  DCT log-spectrum + LinearSVC, 5-fold CV, warn > 0.80
src/features.py       extract_clip (768-d, L2-normalized) / extract_resnet (2048-d), cached as .npy
src/probe.py          StandardScaler + LogisticRegression pipeline; predict_proba → P(synthetic)
src/metrics.py        auroc, eer, expected_calibration_error (15 bins, fraction-positive),
                      bootstrap_ci (2000 resamples, percentile)
src/corruptions.py    jpeg / resize / blur / seeded gaussian noise (Day 4 sweep)
src/calibration.py    fit_temperature (NLL via scipy, T>0 via exp-param) + apply_temperature
tests/test_metrics.py 6 unit tests (incl. the p=0.0 ECE regression)
demo/app.py           Gradio: compression-match upload → CLIP embed → probe → temperature-calibrated
                      P(synthetic); honest reliability note
notebooks/01–10       the day-by-day pipeline (see notebooks/README.md for run order + gates)
notebooks/ablation_resolution.ipynb   the 256px resolution control
notebooks/hardening_checks.ipynb      T2I leakage + T2I bootstrap CIs + temperature json
experiments.md        the running log — every number's source of truth
reports/report.md     the technical report; defense_qa.md — 19 Q&As; figures/ — the 4 figures
```

**Two bugs we found and fixed ourselves (great interview story):**
1. **ECE bin-edge bug** — the first bin excluded predictions of *exactly* 0.0 (asymmetric: 1.0 was
   included). Exactly the regime our headline lives in (P(synthetic) ≈ 0.000 on fakes). Fixed +
   regression-tested.
2. **nb08 `csv` shadowing** — a variable named `csv` overwrote the `csv` module → crash; renamed.
   Also `val_auc()` forgot `model.eval()` → BatchNorm in train mode gave garbage validation scores.

---

## 8. The five questions you WILL be asked (2-line answers to memorize)

**1. "AUROC below 0.5 — isn't that just a bug or flipped labels?"**
No — same probes score 0.997/0.907 in the correct direction on in-dist/SD through the identical
pipeline, and the inversion is generator-*selective* (a label bug would flip everything uniformly).
Mean P(synthetic) on T2I fakes < on reals = genuine inversion; corroborated by Petrželková & Čech
2024 (48.3% acc) and Wu et al. CCS 2024 (23.7% on DALL·E 2).

**2. "Couldn't it be content differences (pose/lighting/demographics), not the generator?"**
Partly — we concede it: the ablation rules out resolution, not content; we did not run a
content-matched eval. But (a) the same pipeline scores 0.91 on SD v1.4, so something
generator-linked changed 2022→2024; and (b) **for security it doesn't matter** — the attacker
submits whatever the newest generator makes, content and all, and the control passes it. The
mechanism narrows; the security conclusion doesn't. *(This concede-then-win move is your strongest
moment — practice it.)*

**3. "Only one training family, ~6k/class, single seed — how solid is this?"**
H1 is multi-seed with disjoint bootstrap CIs. The T2I collapse is single-training-seed but now
carries 2000-resample 95% CIs all below 0.44, across 3 generators × 4 detector designs — it doesn't
hinge on any one cell. Single family is a disclosed limitation and *is the field's known bottleneck*
(Community Forensics: diversity fixes generalization).

**4. "Isn't frozen CLIP obsolete? MFCLIP etc. do better."**
Yes — and we say so: adapted-CLIP methods (MFCLIP) and inversion-based ones (FakeInversion detects
DALL·E 3) beat frozen probes. C4 is deliberately a *floor/reproduction baseline*; our contribution is
the audit (robustness + calibration + collapse), not a better detector.

**5. "So are modern T2I fakes undetectable?"**
No — Ricker 2022: retrain on diffusion → near-perfect (even transfers back to GANs); the in-domain
DCT signal in our own hardening check (0.74–0.86) proves signal exists. Our claim is narrower and
scarier: detectors *deployed today, trained on yesterday's generators*, don't just miss modern fakes
— they confidently mislabel them as real.

*(All 19 questions with full answers: [`defense_qa.md`](defense_qa.md). Weaknesses to volunteer
before being asked: single training family; ~6k/class; single-seed T2I/calibration/C2; DALL·E
n=1123; content confound untested; only JPEG reported; frozen CLIP is a floor; mechanism inferred.)*

---

## 9. Numbers cheat sheet (memorize these twelve)

| # | What | Value |
|---|------|-------|
| 1 | CLIP in-dist AUROC | **0.997** |
| 2 | CLIP → SD (H1) | **0.920 ± 0.015**, CI [0.897, 0.915] |
| 3 | ResNet → SD (H1 baseline) | **0.836 ± 0.021**, CI [0.818, 0.848] — disjoint ✓ |
| 4 | CLIP → SDXL / Flux / DALL·E | **0.310 / 0.411 / 0.343** (all CIs < 0.44) |
| 5 | Fine-tuned C2 → DALL·E | **0.170** [0.152, 0.188] — deepest cell |
| 6 | Mean P(synthetic): reals vs SDXL fakes (CLIP) | 0.031 vs **0.014** — "more real than real" |
| 7 | JPEG cliff | quality ≤ **10** |
| 8 | ECE CLIP: in-dist → SD | **0.020 → 0.239** (~12×) |
| 9 | Temp scaling on CLIP cross-gen | 0.239 → 0.226 — **fails** |
| 10 | Resolution ablation (CLIP SDXL) | 0.310 → **0.289** — collapse survives |
| 11 | T2I leakage probe (DALL·E/SDXL/Flux) | 0.761 / 0.738 / **0.858** (Flux caveat disclosed) |
| 12 | Demo temperature | **T = 1.6832** (val ECE 0.013 → 0.006) |

Seeds: **13** (main), [13, 37, 71] (H1). Sizes: ~6k/class subset; DALL·E 3 n = **1123**.
Features: CLIP **768-d**, ResNet **2048-d**. Preprocessing: **224 px, JPEG-90**. ECE bins: **15**.
Bootstrap: **2000** resamples.

---

## 10. Glossary (one-liners)

- **FFHQ** — Flickr-Faces-HQ, 70k real face photos; our "real" class.
- **StyleGAN** — 2019-era GAN; our training fakes. **GAN** = generator vs discriminator game.
- **Diffusion model** — generates by iteratively denoising; SD v1.4 (2022) is our "near" unseen.
- **T2I** — text-to-image (SDXL, Flux, DALL·E 3); the modern generation where everything collapses.
- **CLIP** — OpenAI model trained to match images↔captions on 400M pairs; its image embeddings
  encode broad semantics; we use ViT-L/14, frozen.
- **Linear probe** — a linear classifier on frozen features; tests what the features already "know".
- **Logit** — the raw score before the sigmoid; sigmoid(logit) = probability.
- **DCT** — discrete cosine transform (JPEG's frequency domain); GANs leave periodic artifacts there.
- **Shortcut learning / leakage** — model exploits an accidental correlate (file format) instead of
  the real signal (the face).
- **In-distribution** — test data like the training data (held-out StyleGAN). **OOD / shift** —
  unlike it (new generators).
- **Directional reproduction** — same *direction* of effect as the original paper, not same numbers
  (different data/domain/scale — and we say so).

---

## 11. If someone asks "what would you do next?"

1. **Content-matched evaluation** — close the one untested confound (match pose/lighting/demographics
   between reals and T2I, re-score).
2. **3-seed re-run of the T2I cells** — make the headline's training variance match H1's rigor.
3. **Train on diverse generators** (Community Forensics direction) — does the collapse disappear?
4. **Adaptation-based detectors** (MFCLIP, FakeInversion) under the same audit — do *they* stay
   calibrated under shift?
5. **Adaptive attacker** — we assumed a passive one; an attacker who queries the detector can evade
   more directly.
6. Full corruption suite (resize/blur/noise), MTCNN-aligned re-run, per-generator C3 numbers.
