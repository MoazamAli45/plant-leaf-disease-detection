# Phase 7: more field data, a larger model, and a test from an independent source

> **Status:** protocol fixed on 2026-11-18, before any Phase 7 model was trained or evaluated.
> Results (§6) are taken from `ml/results/p7_*/` by `python -m leafdx.field.phase7 report`.
> Any later change to this protocol is listed in §7 with its date.

## 1. Goal

Phase 6 ([`field.md`](field.md)) raised accuracy on held-out PlantDoc photos from 18% to 54% by
fine-tuning MobileNetV1 on about 45 labelled PlantDoc photos per class. Its learning curve had
not levelled off, and both training and test photos came from one web-collected source.
Phase 7 asks:

1. Does **more labelled field data** from a second source (photos taken in plantations) raise
   accuracy further?
2. Does a **larger network** (EfficientNetB0, about 8 MB in the browser) help, now that the
   app may use it?
3. How well do the models do on **photos from a source never used for training**, which is
   closer to what a new user's photos would be?

## 2. Data

| Set | Source | Images | Used for |
|---|---|---|---|
| PlantDoc field-train / val / test | PlantDoc, Phase 6 split (unchanged) | 1,278 / 381 / 898 | train / selection / report |
| FieldPlant-train / val / test | FieldPlant (Moupojou et al., 2023), CC BY 4.0 | 1,159 / 349 / 812 leaf crops | train / selection / report |
| CD&S | CD&S (Ahmad et al., 2021), corn Gray leaf spot and Northern Leaf Blight, `Dataset_Original` | 1,020 | **report only** (independent source) |
| Lab check | leak-free clean test, 20 per class (as Phase 6) | 746 | forgetting |
| Lab replay | clean train, 50 per class (as the deployed Phase 6 model) | 1,900 | mixed into training |

- **FieldPlant** (`python -m leafdx.data.extra_field fieldplant`): 5,156 photos from plantations
  in Cameroon, with leaves boxed under the supervision of plant pathologists. Its class names
  follow PlantDoc's, and the same mapping rules are applied
  (`ml/resources/fieldplant_to_plantvillage.csv`). Seven classes map to the model's 38: corn
  Northern Leaf Blight, Gray leaf spot, Common rust and healthy; tomato healthy, Yellow Leaf
  Curl Virus and mosaic virus. Cassava, other corn disorders and the ambiguous tomato classes
  ("Brown Spots", "blight leaf") are not used. Each leaf box becomes one image (5% margin).
  Crops from one photo, and from near-duplicate photos (D4 pHash ≤ 6 bits), stay in one split;
  split 50/15/35, stratified by class, seed 42. Northern Leaf Blight is 71% of the crops.
- **CD&S** (`python -m leafdx.data.extra_field cds`): handheld field photos of corn from the
  United States. Its OSF project states no licence, so it is **used only for testing**, never for
  training, and its images are not redistributed. Only its two classes that exist in the
  model are used (Northern Leaf Spot has no counterpart).
- **Plant Pathology 2020** (apple) is not used: its competition rules have not been accepted,
  and its terms could not be checked.

## 3. Starting models

Seed-42 Phase 3 models (`ml/models/_export/p3_*/inference.keras`), as in Phase 6:
**MobileNetV1** (99.06% lab check) and **EfficientNetB0** (99.60% lab check).

## 4. Methods

Recipe from Phase 6, unchanged unless stated:
- fine-tune the whole network, Adam 3e-5, batch 32;
- at most 15 epochs, early stopping on the loss of the pooled validation set (PlantDoc-val +
  FieldPlant-val) with patience 3, best weights restored;
- batch normalisation in inference mode;
- random resized crop, flips and colour jitter;
- 50 lab replay images per class;
- 3 seeds (0, 1, 2).

| Id | Field training data |
|---|---|
| **P** | PlantDoc field-train (as Phase 6) |
| **PF** | PlantDoc field-train + FieldPlant-train, with FieldPlant capped at **100 crops per class** (so Northern Leaf Blight does not dominate; 390 crops) |
| **PF-long** | as PF, at most 30 epochs with patience 5. Run **only if** in PF the best epoch is ≥ 13 for at least two of the three seeds of that model (i.e. training was still improving) |

Each method is run for both models. Every model is evaluated with and without test-time
augmentation (4 views, as the app). The deployed Phase 6 model is also evaluated on the new
test sets, as the "before" reference.

## 5. Metrics and decision rule

- **Selection score (field-val):** the mean of PlantDoc-val accuracy and FieldPlant-val
  balanced accuracy (mean per-class recall). Balanced accuracy is used for FieldPlant because
  of its class imbalance.
- **Reported (test):**
  - PlantDoc field-test accuracy (primary; comparable with Phase 6);
  - FieldPlant-test accuracy and balanced accuracy;
  - CD&S accuracy (38-way prediction, as everywhere) and corn accuracy;
  - macro-F1 and ECE;
  - lab check accuracy;
  - for the deployed model, the full leak-free lab test (11,599).
- **Deployment rule.** Among methods with lab check accuracy within 2 pp of their own starting
  model, take the best on the selection score (TTA counted as part of the method). Deploy it
  only if:
  - its TF.js float16 model is at most 10 MB;
  - it passes the browser checks: same top-1 as Keras on ≥ 98% of verification images, with
    the same check for TTA and Grad-CAM;
  - it beats the deployed Phase 6 model on the selection score.

  Within the chosen method, the seed with the best selection score is deployed, and the
  method's mean over seeds is reported next to it (as in Phase 6). Test sets are not used for
  any choice.

## 6. Results

All numbers are read from `ml/results/p7_*/` (`figures/phase7/results.csv`, `runs.csv`,
`diagnostics.csv`). "±" is the standard deviation over three seeds. All numbers in this table
use test-time augmentation (4 views, as the app); the single-view rows are in `results.md`.

### 6.1 Main table (TTA)

| Model | Field training data | Selection (val) | PlantDoc test | FieldPlant test, balanced | CD&S | Lab check |
|---|---|---|---|---|---|---|
| MobileNetV1 | none (lab only) | 21.0 | 20.0 | 22.1 | 52.1 | 99.06 |
| EfficientNetB0 | none (lab only) | 17.0 | 19.4 | 22.6 | 48.6 | 99.60 |
| MobileNetV1 | PlantDoc (Phase 6 app model) | 42.1 | 54.3 | 24.9 | 60.0 | 97.99 |
| MobileNetV1 | P | 38.3 ± 1.6 | 50.6 ± 1.3 | 27.7 ± 2.2 | 66.6 ± 4.9 | 97.59 |
| MobileNetV1 | PF | 54.9 ± 1.1 | 50.6 ± 1.8 | 61.8 ± 0.9 | 60.9 ± 2.0 | 97.99 |
| EfficientNetB0 | P | 39.5 ± 0.3 | 58.9 ± 0.7 | 27.9 ± 1.9 | 66.6 ± 3.0 | 99.33 |
| EfficientNetB0 | PF | 63.1 ± 1.2 | 58.8 ± 1.7 | 74.8 ± 1.3 | 71.3 ± 2.3 | 99.33 |
| EfficientNetB0 | **PF-long** | **64.8 ± 3.1** | **59.9 ± 1.1** | **74.2 ± 2.7** | **68.7 ± 2.6** | 99.42 |

FieldPlant-test plain accuracy (TTA): EfficientNetB0 PF 85.3 ± 1.1, PF-long 85.4 ± 1.0;
Phase 6 app model 50.0. CD&S corn accuracy (right crop) is 99.7–99.9% for every fine-tuned
model; the errors are between its two corn diseases.

PF-long was run because EfficientNetB0's PF runs had their best epoch at 12, 13 and 15 (§4);
MobileNetV1's were at 7, 12 and 11, so it was not run for MobileNetV1. PF-long stopped at epochs
19, 20 and 19 (best 14, 15, 14).

### 6.2 Decision (validation only)

- **Eligible:** all methods keep lab check within 2 pp of their starting model (EfficientNetB0
  99.33–99.42 vs 99.60; MobileNetV1 97.59–97.99 vs 99.06).
- **Best mean selection score:** EfficientNetB0 PF-long with TTA, 64.8 ± 3.1.
- **Tie rule:** EfficientNetB0 PF without TTA (64.0 ± 0.5), PF-long without TTA (64.2) and PF
  with TTA (63.1) are within 3.1 (the larger seed SD), so the train–validation gap decides.
  The two methods' gaps are practically equal (PlantDoc 24.7 vs 24.5 pp; FieldPlant balanced
  10.2 vs 10.7 pp; mean of the two 17.5 vs 17.6 pp), and the models are the same size, so the
  higher selection score stands: **PF-long with TTA**.
- **No lucky seed:** its mean (64.8) beats the Phase 6 app model (42.1).
- **Seed:** seed 1 has the best selection score (67.5) and is deployed.
- **Size:** TF.js float16 is 8.4 MB (limit 10 MB).

### 6.3 The deployed model (EfficientNetB0, PF-long, seed 1, TTA)

`figures/phase7/deployed.json`. Phase 6 app model (MobileNetV1) for comparison.

| Test set | Images | Phase 6 app model | Deployed (95% CI) |
|---|---|---|---|
| PlantDoc field-test | 898 | 54.3 | **60.8** (57.6–64.1) |
| FieldPlant test | 812 | 50.0 | **86.6** (84.2–88.9) |
| FieldPlant test, balanced | 812 | 24.9 | **77.3** (71.4–84.9) |
| CD&S (independent source) | 1,020 | 60.0 | **69.2** (66.7–72.2) |
| Lab test, leak-free | 11,599 | 97.78 | **99.03** |

Single view (no TTA): PlantDoc field-test 57.0%, lab 98.85%. PlantDoc field-test macro-F1 57.3,
crop accuracy 77.7%, ECE 0.086. The seed-1 numbers are above the method's mean (59.9 on
PlantDoc test): it was chosen on validation, so part of that is luck; the mean is the
expected result of the method.

**Browser checks** (`figures/phase7/tfjs_verify*.json`, 100 images: 76 lab, 24 PlantDoc
field-test): the TF.js float16 model gives the same top class as Keras on all 100 with the
WebAssembly and CPU backends (largest probability difference 0.007); the app's TTA agrees with
the Python TTA on all 100 (largest difference 0.004); in-browser Grad-CAM has a median
correlation of 0.999997 with TensorFlow's (minimum 0.996; same hottest cell on 99 of 100). One
view takes 28 ms (median) with WebAssembly in Node. The converter stored 24 folded
batch-normalisation biases with shape [1, 1, 1, C], which the WebAssembly backend rejects;
`deploy.py` now declares them as [C] (same values) before the checks.

**Per class** (`figures/phase7/per_class_deployed.md`, against the Phase 6 app model, TTA):
- **PlantDoc test:** 17 of 28 classes better, 9 worse, 2 unchanged. The largest gains are
  *Cherry: Healthy* (15 → 85%), *Corn: Gray leaf spot* (22 → 61%), *Tomato: Late blight*
  (34 → 63%) and *Tomato: Early blight* (23 → 48%). The largest losses are *Tomato: Septoria
  leaf spot* (65 → 49%), *Tomato: Leaf Mold* (72 → 56%), *Squash: Powdery mildew* (91 → 80%)
  and *Apple: Cedar apple rust* (71 → 61%). Each test class has 19–65 images (one has 1), so a
  change of 10 pp is often only 3–6 photos.
- **FieldPlant test:** all 7 classes better, for example *Tomato: Healthy* 12 → 93% and
  *Corn: Northern Leaf Blight* 64 → 86%. *Tomato: Mosaic virus* stays low (29%, 7 images).
- **CD&S:** *Northern Leaf Blight* stays at 99%; *Gray leaf spot* rises from 24% to 41%, and
  most of the remaining errors call it *Northern Leaf Blight* (246 of 523 photos). This
  confusion between the two corn diseases is the main error on CD&S.

**Confidence bands** (`figures/phase7/confidence_bands.md`; PlantDoc-val + FieldPlant-val,
TTA). The app says "confident" at a top probability of at least 0.7, "uncertain" from 0.4 and
"not sure" below. For the deployed model these bands cover 67%, 23% and 10% of validation
photos and are right 87%, 51% and 28% of the time (Phase 6 app model: 42%, 35% and 23% of
photos; 80%, 52% and 23% right). The bands separate right from wrong answers well, so the
thresholds were kept. On the test sets (PlantDoc, FieldPlant and CD&S) they are right 83%, 49%
and 24% of the time.

### 6.4 Overfitting checks

| Model, method | Best epoch | PlantDoc train − val (pp) | FieldPlant train − val, balanced (pp) |
|---|---|---|---|
| EfficientNetB0 PF-long | 14, 15, 14 | 22.8, 26.4, 25.1 | 5.0, 9.5, 16.2 |
| EfficientNetB0 PF | 12, 13, 15 | 23.1, 24.8, 25.5 | 6.7, 11.2, 14.0 |
| EfficientNetB0 P | 12, 11, 12 | 22.9, 22.1, 22.2 | – |
| MobileNetV1 PF | 7, 12, 11 | 15.1, 16.3, 17.0 | 4.4, 9.9, 7.6 |

- **There is a train–validation gap** of about 25 pp on PlantDoc: the model gets about 78% of
  its own (unaugmented) PlantDoc training photos right and about 54% of the validation
  photos. The gap is about the same for P, PF and PF-long, so the extra data and the longer
  training did not make it worse. The larger network has a larger gap than MobileNetV1 (about
  16 pp), but also higher validation and test accuracy.
- **Early stopping guarded against overtraining.** Training stopped after the pooled
  validation loss had not improved for 5 epochs, and the weights of the best epoch were
  restored (`figures/phase7/loss_curves.png`).
- **The choice did not overfit validation.** For the chosen method PlantDoc test accuracy
  (59.9) is not below PlantDoc val accuracy (54.9), and on PlantDoc test it ranks first, as on
  validation. On CD&S, PF (71.3) is slightly ahead of PF-long (68.7), within about one seed SD.
- **On FieldPlant the gap is smaller** (5–16 pp), but FieldPlant test photos come from the
  same plantations and photographers as its training photos.

### 6.5 The independent test (CD&S)

CD&S was never used for training or for any choice. Adding FieldPlant (which includes corn)
raised CD&S accuracy for EfficientNetB0 from 66.6 (P) to 71.3 (PF) and 68.7 (PF-long); the
Phase 6 app model gets 60.0 and the lab-only models about 50. So part of the FieldPlant gain
carries over to photos from a third source. CD&S has only two classes (Gray leaf spot and
Northern Leaf Blight, both corn), so it tests one crop, not the whole model.

### 6.6 What this does and does not show

- **More field data and a larger network both helped.** On PlantDoc test the larger network
  adds about 8 pp (50.6 → 58.8 with the same data). FieldPlant data adds little on PlantDoc
  test but much on FieldPlant and CD&S.
- **FieldPlant numbers are in-source.** 85% on FieldPlant test is for photos like the training
  photos; CD&S (69%) is closer to what a new user would see, for corn.
- **Only seven classes have FieldPlant data**; the other 31 rely on PlantDoc alone.
- **The model still makes many mistakes on field photos** (about 4 in 10 on PlantDoc test).


## 7. Deviations from this protocol

1. **Overfitting checks (added 2026-11-19, before any Phase 7 fine-tuning run had finished;
   only the reference evaluations of existing models had been seen).**
   `python -m leafdx.field.phase7 diagnose` adds, for every fine-tuned run:
   - **train–validation gap:** accuracy on the run's own field training images (PlantDoc
     field-train; FieldPlant-train balanced accuracy for PF), without augmentation, minus the
     same metric on validation;
   - **best epoch** and training/validation loss curves (`figures/phase7/loss_curves.png`);
   - **95% bootstrap intervals** (1,000 resamples) for every test score.

   The deployment rule (§5) is tightened in two ways:
   - **No lucky seed.** The chosen method must beat the deployed Phase 6 model on its *mean*
     selection score over three seeds, not only on its best seed.
   - **Simpler model on a tie.** If two eligible methods differ in mean selection score by less
     than the larger of their seed standard deviations, the one with the smaller
     train–validation gap is preferred (on a further tie, the smaller model).

   Test sets are still used for no choice.
