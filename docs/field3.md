# Phase 8: more field sources, stronger training, three independent tests

> **Status:** protocol fixed on 2026-11-29, before any Phase 8 model was trained or any
> Phase 8 image was shown to a model. Data counts in §2 are filled in after the downloads
> (they are facts about the data, not results). Results (§6) come from `ml/results/p8_*/` via
> `python -m leafdx.field.phase8 report`. Later changes are listed in §7 with their date.

## 1. Goal

The deployed Phase 7 model (EfficientNetB0; [`field2.md`](field2.md)) scores 61% on PlantDoc
field-test and 69% on CD&S, the only test from a source never used for training. Phase 7 found
that labelled field photos are what helps most, and that the model fits its training photos
much better than new ones (about 25 pp). Phase 8 asks:

1. Do **more field sources** (three new datasets, CC BY 4.0) raise accuracy?
2. Do **stronger training regularisers** (label smoothing with MixUp/CutMix) or **lab photos
   pasted onto real field backgrounds** help, and do they shrink the train–validation gap?
3. How well does the result do on **three independent sources** (corn, tomato, potato) that
   are never used for training or for any choice?

## 2. Data

All new datasets are from Mendeley Data, licence **CC BY 4.0** read from the public API and
checked again at download (`python -m leafdx.data.mendeley download`; files checked against
their published SHA-256). Class mappings: `ml/resources/phase8_to_plantvillage.csv`.

| Key | Dataset | Role | Classes used |
|---|---|---|---|
| `grape_gvlid` | GVLiD: GrapeVine Leaf identification of the Diseases (10.17632/wkymf8bhcg.5) | train/val/test | Black rot, Esca, Leaf blight, healthy |
| `maize_mld` | MLD: Multi-Class Maize Leaf Disease Image Dataset from Bangladesh (10.17632/3myfctrgk3.1) | train/val/test | Gray leaf spot, healthy |
| `potato_et` | Potato Leaf (Healthy and Late Blight), Ethiopia (10.17632/v4w72bsts5.2) | train/val/test | Late blight, healthy |
| `tomato_bd` | Tomato leaf diseases, Bangladesh (10.17632/93h9p62kg4.1) | **test only** | Bacterial spot, Early blight, Late blight, Leaf Mold, Spider mites, Leaf Curl Virus (→ Yellow Leaf Curl Virus, approximate), healthy |
| `potato_id` | Potato Leaf Disease Dataset in Uncontrolled Environment, Indonesia (10.17632/ptz377bwb8.1) | **test only** | Phytophthora (→ Late blight), healthy |
| CD&S | as Phase 7 | **test only** | Gray leaf spot, Northern Leaf Blight |

Photos after mapping, grouping and the leakage checks (`figures/phase8/data_summary.json`,
`data_per_class.csv`):

| Key | Train (before the cap of 100 per class) | Val | Test |
|---|---|---|---|
| `grape_gvlid` | 1,739 | 519 | 1,219 (capped to 200 per class: 800) |
| `maize_mld` | 492 | 145 | 339 |
| `potato_et` | 213 | 60 | 142 |
| `tomato_bd` (test only) | – | – | 1,576 |
| `potato_id` (test only) | – | – | 548 |

Kept from Phase 7: PlantDoc field-train/val/test, FieldPlant-train/val/test, lab check (746)
and lab replay (50 per class).

- **Not used:** maize_mld "Leaf Blight" (in Bangladesh this may be Southern rather than
  Northern corn leaf blight, the model's class), "Fall Armyworm" (a pest, no class); classes
  of other datasets without a counterpart (insect damage, leaf miner, nematode, bacteria,
  fungi, virus, "Cercospora leaf mold"). PlantWild and PlantSeg (CC BY-NC-ND 4.0, and collected
  from web image search like PlantDoc, so likely to overlap its test photos) and mixed-source
  collections that may contain PlantVillage or PlantDoc images are not used.
- **Splits.** For each train/val/test source, photos are grouped by near-duplicate
  (D4 pHash distance ≤ 6 bits, as PlantDoc and FieldPlant) and split 50/15/35 by group,
  stratified by class, seed 42. Test-only sources use all mapped photos.
- **Leakage checks.** Every training image of a new source is compared with every image of
  every validation and test set (PlantDoc, FieldPlant, the new sources, the three independent
  sources) and with the leak-free lab test; training images within 6 bits of any of them are
  dropped. Independent test photos within 6 bits of any training image (any source, including
  lab replay) are dropped from the test. Counts are reported.
- **Caps.** In training, each new source contributes at most **100 photos per class** (as
  FieldPlant in Phase 7). To bound evaluation time on a CPU, the new in-source test sets keep
  at most 200 photos per class (seed 0); validation and independent test sets are not capped.

## 3. Starting model

EfficientNetB0, seed-42 Phase 3 model (`ml/models/_export/p3_efficientnet_b0/inference.keras`),
as Phase 7. MobileNetV1 is not run again (Phase 7: lower on every field set).

## 4. Methods

Recipe of the Phase 7 deployed method (PF-long), unchanged unless stated: whole network
fine-tuned, Adam 3e-5, batch 32, at most 30 epochs, early stopping with patience 5 on the
loss of the pooled validation set, best weights restored, batch normalisation in inference
mode, random resized crop/flip/colour jitter, 50 lab replay images per class, seeds 0, 1, 2.
The pooled validation set is PlantDoc-val + FieldPlant-val + the three new validation sets.

| Id | Training data | Extra |
|---|---|---|
| **R** | Phase 7 PF-long (PlantDoc + FieldPlant), its three existing seeds | none (reference; evaluated on the new sets, not retrained) |
| **D** | R's data + the four new sources (≤ 100 per class each) | none |
| **DT** | as D | label smoothing 0.1; each batch gets MixUp (α = 0.2) or CutMix (α = 1.0) with probability ½ each |
| **DB** | as D | each lab replay image is, with probability ½, cut out from its plain background and pasted onto a random 224 × 224 crop of a FieldPlant-train photo taken away from all annotated leaf boxes |
| **DTB** | as D, with both extras | run **only if** DT and DB both have a higher mean selection score (with TTA) than D |

With label smoothing or MixUp/CutMix the loss is computed on soft labels; validation loss
(for early stopping) stays the plain cross-entropy on the validation images.

Every model is evaluated with and without test-time augmentation (4 views, as the app).

## 5. Metrics and decision rule

- **Selection score (validation only):**
  ½ × PlantDoc-val accuracy + ½ × mean over FieldPlant-val, grape_gvlid-val, maize_mld-val
  and potato_et-val of balanced accuracy. PlantDoc keeps half the weight because
  it covers 28 of the 38 classes; the other sources cover 2–7 each.
- **Reported (test):** top-1 accuracy, top-3 accuracy, balanced accuracy, crop accuracy and
  95% bootstrap intervals on PlantDoc test, FieldPlant test, the four new in-source tests and
  the three independent tests (CD&S, tomato_bd, potato_id); lab check accuracy; for the
  deployed model, the full leak-free lab test (11,599). Train–validation gap, best epoch and
  loss curves for every run (as Phase 7).
- **Deployment rule.** Eligible: lab check within 2 pp of the starting model (99.60%). Among
  eligible methods (TTA counted as part of the method) take the best on the *mean* selection
  score over three seeds; if two differ by less than the larger of their seed standard
  deviations, prefer the smaller train–validation gap, then fewer extras. Deploy it only if
  - its mean selection score beats R's mean selection score by **more than the larger of the
    two seed standard deviations** (a clear gain, not seed noise);
  - its mean PlantDoc-val accuracy is not more than 1 pp below R's (no trading PlantDoc for
    the new sources);
  - its TF.js float16 model is at most 10 MB and passes the browser checks (same top-1 as
    Keras on ≥ 98% of verification images, TTA and Grad-CAM checks, WebAssembly and CPU).

  Within the chosen method, the seed with the best selection score is deployed; the method's
  mean is reported next to it. Test sets, including the three independent ones, are used for
  no choice. If no method passes, the Phase 7 model stays deployed and that is reported.

## 6. Results

From `ml/results/p8_*/` (`figures/phase8/results.csv`, `runs.csv`, `diagnostics.csv`). All
numbers with test-time augmentation (4 views, as the app); "±" is the standard deviation over
three seeds. Single-view rows are in `results.md`.

### 6.1 Main table

| Method | Selection (val) | PlantDoc val | PlantDoc test | FieldPlant test, bal. | Grape test, bal. | Maize test, bal. | Potato (ET) test, bal. | CD&S | Potato (ID) | Tomato (BD) | Lab check |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lab only (Phase 3 starting model, 1 seed) | 28.4 | 18.4 | 19.4 | 22.6 | 7.1 | 76.7 | 67.8 | 48.6 | 6.4 | 4.9 | 99.73 |
| R (Phase 7 method; seed 1 = previous app model) | 55.8 ± 1.7 | 54.9 ± 0.3 | 59.9 ± 1.1 | 74.2 ± 2.7 | 35.4 ± 3.0 | 47.7 ± 5.0 | 56.4 ± 3.6 | 68.7 ± 2.6 | 14.9 ± 4.6 | 5.3 ± 1.7 | 99.24 |
| D | 71.0 ± 0.6 | 54.1 ± 1.5 | 58.9 ± 0.9 | 72.9 ± 2.9 | 81.0 ± 1.4 | 99.1 ± 0.0 | 99.7 ± 0.2 | 65.5 ± 2.6 | 28.5 ± 5.3 | 4.7 ± 1.6 | 99.29 |
| **DT** | **73.9 ± 1.1** | **57.9 ± 1.8** | **62.4 ± 0.2** | 75.7 ± 3.7 | 81.3 ± 1.8 | 99.0 ± 0.2 | 100.0 ± 0.0 | 66.0 ± 1.1 | 32.0 ± 1.8 | 6.0 ± 1.8 | 99.55 |
| DB | 70.8 ± 1.8 | 53.0 ± 2.7 | 58.6 ± 2.8 | 67.3 ± 2.3 | 79.2 ± 3.0 | 99.3 ± 0.2 | 99.5 ± 0.5 | 64.1 ± 2.6 | 33.4 ± 6.5 | 5.6 ± 0.8 | 98.88 |

CD&S, Potato (ID) and Tomato (BD) are the independent sources (never trained on, never used
for a choice); for R, every new source is unseen. DTB was **not run**: DB's mean selection
score (70.8) is not above D's (71.0), so the condition of §4 is not met.

### 6.2 Decision (validation only)

- **Eligible:** all methods keep lab check within 2 pp of the starting model (99.60 with one
  view, 99.73 with TTA; lowest: DB, 98.88 with TTA).
- **Best mean selection score:** DT with TTA, 73.9 ± 1.1. The next, D (71.0 ± 0.6), is 2.9
  below, more than either SD, so there is no tie.
- **Clear gain over R:** 73.9 − 55.8 = 18.1, more than the larger SD (1.7).
- **PlantDoc not traded away:** PlantDoc-val 57.9 against R's 54.9.
- **Seed:** seed 0 has the best selection score (74.8) and is deployed.
- **Size and browser checks:** 8.4 MB; see §6.3.

### 6.3 The deployed model (DT, seed 0, TTA)

`figures/phase8/deployed.json`; previous app model = R seed 1 (the Phase 7 model).

| Test set | Images | Previous app model | Deployed (95% CI) | Top-3 | Right crop |
|---|---|---|---|---|---|
| PlantDoc field-test | 898 | 60.8 | **62.5** (59.2–65.9) | | 79.4 |
| FieldPlant test | 812 | 86.6 | 85.3 (82.6–87.7) | 99.1 | 99.9 |
| Grape (GVLiD) test | 800 | 33.9 | **80.8** (78.0–83.2) | 99.6 | 99.9 |
| Maize (MLD) test | 339 | 44.5 | **98.8** (97.6–99.7) | 99.7 | 100 |
| Potato (Ethiopia) test | 142 | 39.4 | **100** | 100 | 100 |
| *Independent:* CD&S | 1,020 | 69.2 | 64.7 (62.0–67.6) | 98.7 | 99.9 |
| *Independent:* Potato (Indonesia) | 548 | 20.3 | **29.9** (25.9–33.8) | 56.0 | 34.5 |
| *Independent:* Tomato (Bangladesh) | 1,576 | 6.2 | 5.3 (4.2–6.4) | 14.9 | 80.1 |
| Lab test, leak-free | 11,599 | 99.03 | 98.97 | | |

Single view: PlantDoc field-test 59.6%, lab 98.67%. PlantDoc field-test macro-F1 58.1, ECE
0.092.

**Browser checks** (`figures/phase8/tfjs_verify*.json`, 100 images): same top class as Keras
on 100/100 with WebAssembly (largest probability difference 0.006) and with the CPU backend (0.006); app TTA vs
Python TTA 100/100 (largest difference 0.005); in-browser Grad-CAM median correlation
0.999998 (minimum 0.99998). 28 ms per view with WebAssembly in Node.

**Confidence** (`figures/phase8/confidence_bands.md`, pooled validation sets): "confident"
answers (58% of photos) are right 95% of the time (previous app model: 76%), "uncertain" 79%,
"not sure" 33%. On the pooled test sets the deployed model says "not sure" for 35% of photos
(previous: 16%) and its "confident" answers are right 91% (previous: 65%). The thresholds
were kept.

### 6.4 Overfitting checks

| Method | Best epoch (of max 30) | PlantDoc train − val (pp) | New sources train − val, balanced (pp) |
|---|---|---|---|
| R | 14, 15, 14 | 24.7 | – (not trained on them) |
| D | 13, 12, 16 | 26.1 | 1.8 |
| **DT** | 30, 30, 26 | **23.8** | 1.2 |
| DB | 11, 11, 20 | 23.5 | 2.0 |

- Label smoothing with MixUp/CutMix did not widen the PlantDoc gap (23.8 vs 24.7 pp for R)
  while raising validation and test accuracy.
- **DT was still improving at the 30-epoch limit** for two of three seeds. The protocol did
  not provide a longer run, so none was made; longer training might add a little.
- On the new sources the gap is 1–2 pp, but those test photos come from the same datasets as
  the training photos.

### 6.5 The independent tests

- **Potato (Indonesia):** 15% (R) → 32% (DT). Adding Ethiopian potato photos helps on another
  potato source, but the crop is still often wrong (right crop 35%).
- **CD&S:** 68.7 (R) → 66.0 (DT), a drop of about one seed SD.
- **Tomato (Bangladesh):** about 5% for every model. These are detached leaves photographed on
  white paper with a phone. Every model collapses onto two or three tomato diseases
  (*Septoria leaf spot*, *Leaf Mold*, *Late blight*); *Bacterial spot*, *Early blight*,
  *Spider mites* and *Leaf Curl Virus* are 0% right (`figures/phase8/per_class_deployed.md`).
  The crop is right for 80%. The lab-only starting model scores 4.9% too, so field
  fine-tuning did not cause this failure; the model has never handled these photos. No tomato
  field photos were added in Phase 8 (§7, item 1).

### 6.6 What this does and does not show

- **More sources help where they apply.** The three new datasets raise accuracy on their own
  held-out photos from 34–56% to 81–100%, and the extra potato data helps a different potato
  source. PlantDoc improves by about 2.5 pp.
- **Soft-label training helps and makes confidence more honest**; background pasting does not
  help.
- **Photos from a new source can still fail badly.** The tomato result shows that a change in
  camera, lighting and background, with no field clutter at all, can drop accuracy to about
  5%. Accuracy on PlantDoc, FieldPlant or the new in-source tests should not be read as the
  accuracy a new user would get.


## 7. Deviations from this protocol

1. **`tomato_pk` dropped; leakage check extended (2026-11-29, after the data preparation and
   before any Phase 8 model was trained or evaluated).**
   - Of `tomato_pk`'s "7,200 images", 6,000+ are augmented copies (its `Augmented Dataset`
     folder); only 830 are original photos. Of those, 320 are within 6 bits of a PlantDoc
     image, 311 of them with an identical hash (distance 0): 153 match PlantDoc field-train,
     60 field-val and 107 field-test. A source that copies PlantDoc is neither a new field
     source nor safe to split, so `tomato_pk` is not used at all. Tomato is therefore covered
     only by PlantDoc and FieldPlant in training, and by `tomato_bd` as an independent test.
   - The check of §2 removed training photos close to evaluation photos, but not the
     reverse for the new sources' own validation and test splits. It now also drops
     validation and test photos of every new source that are within 6 bits of any training
     photo (PlantDoc, FieldPlant, lab train split, new sources), and reports how many photos
     of each new source are close to any PlantDoc or FieldPlant photo (none, for the sources
     kept).
