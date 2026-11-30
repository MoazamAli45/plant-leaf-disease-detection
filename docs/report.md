# Leakage, Field Shift and Deployment: Re-examining Plant Leaf Disease Classification with CNNs and MobileNets

**Syed Moazam Ali**

Technical report, November 2026. Code, data manifests, results and this report:
<https://github.com/MoazamAli45/plant-leaf-disease-detection>

> Every number in this report is produced by a script from a run's output files in
> `ml/results/` and `docs/figures/`. File paths are given next to each table. Results are
> mean ± standard deviation over three seeds (42, 43, 44) unless stated otherwise.

## Abstract

We revisit an earlier study of ours [1] that classified 38 plant leaf
disease classes from the New Plant Diseases Dataset (NPD) [2], an offline-augmented
re-release of PlantVillage [3]. In that study a custom CNN reached 90.25% and
MobileNet 95.47% validation accuracy. We first reproduce both models (MobileNet within 0.6 pp;
the CNN 5.7 pp lower). We then audit the dataset and find that **90.3% of the validation images
in the standard 80/20 split are augmented copies of, or other photos of the same leaf as,
training images**. We build a grouped 70/15/15 split and retrain five models (the paper's CNN
with a softmax output, MobileNetV1, MobileNetV2, MobileNetV3-Small and EfficientNetB0) with
three seeds each. Fine-tuned backbones reach 97.5–99.2% accuracy on leak-free test images.
Yet on PlantDoc [4], 2,557 field photographs covering 28 of the classes,
every model falls to 7–18%, a gap of 81–85 pp that a better lab score does not close. The
models are confidently wrong in the field, so a confidence threshold does not catch these
errors. Grad-CAM and counterfactual masking show that fine-tuned models do look at the leaf
on lab images. Ablations show that the paper's augmentation does not help, and that the
paper's frozen backbone costs 4.7 pp. Full INT8 quantisation is almost lossless for
MobileNetV1 (−0.54 pp, 3.55 MB, 1.4 ms on a laptop CPU) but breaks EfficientNetB0 and
MobileNetV3-Small. Finally, fine-tuning MobileNetV1 on 1,278 labelled PlantDoc photos, with
lab images mixed in and test-time augmentation, raises accuracy on 898 held-out field photos
from 18.2% to 54.3% (53.1 ± 1.3% over three seeds) while lab accuracy falls by 0.8 pp, and
reduces the field calibration error from 60% to 7%. Methods that use no field labels gain only
2–4 pp. Adding 390 labelled leaf crops from a second field dataset, FieldPlant [17], and
moving to EfficientNetB0 raises the mean over three seeds to 59.9% on PlantDoc field-test and
85.4% on FieldPlant test, and to 68.7% on 1,020 corn photos from an independent source never
used for training or selection (CD&S [18]), against 60.0% for the MobileNetV1 model. Three
more field datasets [19–21] with label smoothing and MixUp/CutMix raise PlantDoc field-test to
62.4% and held-out photos of the new sources to 81–100%, and double accuracy on independent
potato photos (15% → 32%) [22]; yet on independent tomato leaves photographed on paper [23]
every model is right only about 5% of the time, so accuracy on a new source cannot be taken
for granted. We deploy the chosen EfficientNetB0 (62.5% PlantDoc field-test, 99.0% leak-free
lab test, 8.4 MB) in an offline progressive web app that classifies in the browser and states
the measured field accuracy on every result.

## 1. Introduction

Image classifiers for plant disease regularly report accuracies above 95% on PlantVillage-
derived datasets [5]. Our earlier study, by Ali Usman and Syed Moazam Ali [1], is one of
them: a three-block CNN trained from scratch and an ImageNet-pretrained MobileNet
[6] reached 90.25% and 95.47% validation accuracy on NPD.

Two questions decide whether such numbers mean anything for a farmer with a phone:

1. **Is the validation set independent of the training set?** NPD was produced by augmenting
   PlantVillage photos offline (flips, rotations, colour changes) and then splitting the
   resulting files at random. Copies of one photo can therefore land on both sides of the
   split. This is a form of data leakage [7].
2. **Does lab accuracy transfer to field photos?** PlantVillage leaves were photographed one
   at a time on a uniform background. Mohanty et al. already observed accuracy dropping to
   31.4% on images collected online [5], and a model trained on 8 background
   pixels alone reaches 49% on PlantVillage [8].

This report answers both questions for our own models and goes further. Contributions:

- **A reproduction** of the original two models, with every unstated choice listed as a
  numbered assumption (§4.1, `docs/reproduction.md`).
- **A leakage audit of NPD** that links images by source-photo file names, upstream leaf
  identifiers, file hashes and a rotation- and mirror-invariant perceptual hash (§3).
- **A grouped split** and a three-seed comparison of five architectures, reported on
  leak-free test images and on field photos (§5.2–5.3).
- **An analysis of why field accuracy fails** (§5.3), **what the models look at** (§5.4),
  **ablations** of the original design choices (§5.5), and **on-device efficiency** after
  quantisation (§5.6).
- **An offline web application** that runs the selected model in the browser and
  communicates its limits honestly (§6).

## 2. Related work

**PlantVillage and its derivatives.** Hughes and Salathé released the PlantVillage images
[3]. Mohanty et al. trained AlexNet and GoogLeNet on 54,306 of them and reached
99.35% on held-out data, but 31.4% on images taken under other conditions
[5]. NPD [2] re-released the data with offline augmentation and a
fixed 80/20 split; it is widely used through Kaggle.

**Dataset bias.** Noyan showed that PlantVillage carries capture bias: 8 background pixels
predict the class with 49% accuracy against 2.6% chance [8]. PlantDoc
[4] was collected from the web to provide field images with the same
crop and disease names.

**Leakage.** Kaufman et al. define leakage as information in the training data that would not
be available at prediction time, and recommend a strict separation between learning and
evaluation data [7]. Augmented copies or repeat photos of one leaf shared
between training and evaluation sets are an instance of this.

**Models and tools.** We use MobileNetV1 [6], MobileNetV2
[9], MobileNetV3-Small [10] and EfficientNetB0
[11]; Grad-CAM [12] for explanations; expected
calibration error [13]; integer quantisation [14]; and
the DCT perceptual hash [15].

## 3. Data and leakage audit

Details: `docs/dataset_card.md`; numbers from `docs/figures/data_audit/summary.json` and
`recheck_newpixel.json`.

**Datasets.** NPD version 2 has 87,867 images (70,295 train, 17,572 validation) in 38 classes
of 14 crops. Of these, 48,239 are original photos and the rest are offline-augmented copies.
PlantDoc has 2,578 field images; 2,557 remain after removing byte-identical files with
conflicting labels and same-label duplicates, covering 28 of the 38 NPD classes through a
hand-written class mapping (`ml/resources/`).

**Linking images.** Two images are linked when any of the following holds:

- **same source photo:** NPD's file names encode the augmentation applied to an original
  (e.g. `_flipLR`, `_180deg`, `_new30degFlipLR`), so copies can be traced to their source;
- **same physical leaf:** PlantVillage's upstream `leaf-map.json` assigns leaf identifiers
  (7,378 leaves cover 69.2% of NPD's images);
- **identical file:** SHA-256;
- **perceptual near-duplicate:** a 64-bit DCT pHash made invariant to the 8 rotations and
  mirrorings of the square, compared within each class. Only exact matches (0 bits) are used
  for grouping. At 2 bits and above pHash also matches different leaves on the same lab
  background.

**Leakage in the standard split.** 90.31% of the validation images (15,869 of 17,572) are
linked to a training image. The first audit reported 87.5%; a file-name pattern
(`_newPixel25`, 2,399 images) was missed then and is counted now. This is a lower bound,
because photos of the same leaf without a leaf identifier are linked only if pHash matches
exactly.

**Grouped split.** Connected components of the link graph form groups (22,133 groups, largest
110 images), which are assigned whole to train, validation or test in a split stratified by
class: 61,485 / 13,185 / 13,171 images. The same missed file-name pattern leaves 11.94% of
test images linked to training images, concentrated in a few classes (98.2% of *Raspberry
healthy*, 93.8% of *Peach healthy*). We therefore report test accuracy on all test images and
on the **leak-free subset** of 11,599 images with no link. The two differ by at most 0.15 pp
for every model (§5.2). A corrected split (v2) can be generated from the fixed parser.

![Share of paper-split validation images with a near-duplicate in training, by pHash distance](figures/eda/leakage_curve.png)

## 4. Methods

### 4.1 Reproduction (Phase 2)

The original paper specifies the architectures, input size (224 × 224), the augmentation
types, 20 epochs and the final metrics, but not the optimiser, learning rate, batch size,
augmentation magnitudes, loss for the sigmoid CNN, or whether the MobileNet backbone was
frozen. We record nine assumptions (A1–A9 in `docs/reproduction.md`). The most consequential:
categorical cross-entropy for both models (A1; binary cross-entropy cannot produce the paper's
loss curve), Adam with learning rate 1e-3 and batch 32 (A4), and a frozen MobileNet backbone
with only the 38,950-parameter head trained (A6). The paper's description of the schedule
admits two readings (100 steps per epoch, or full passes); both were run (A8). Models are
trained on the paper's 80/20 split and evaluated on its validation set, as in the paper.

### 4.2 Corrected and extended experiments (Phase 3)

Changes relative to the reproduction (`docs/experiments.md` §1):

- **Data:** the grouped split; results on the held-out test set and on PlantDoc.
- **CNN head:** softmax instead of sigmoid.
- **Backbones:** MobileNetV1 (α = 1.0), MobileNetV2, MobileNetV3-Small and EfficientNetB0,
  ImageNet-pretrained and **fine-tuned end to end**, each with its own ImageNet preprocessing
  and a head of global average pooling, dropout 0.2 and a 38-way softmax.
- **Augmentation:** the reproduction's transforms and magnitudes, implemented as Keras layers
  run on the GPU.
- **Training:** Adam (1e-3 for the CNN, 1e-4 for fine-tuning), batch 32, up to 20 epochs
  with early stopping on validation loss (patience 5, best weights restored), mixed float16,
  three seeds. Kaggle, 2 × Tesla T4, TensorFlow 2.21.
- **Metrics:** accuracy, macro-F1, per-class precision/recall/F1, confusion matrices, expected
  calibration error (ECE, 15 bins) [13], and accuracy versus coverage when
  predictions below a confidence threshold are withheld.
- **PlantDoc** is evaluated on all 28 mapped classes, with a 38-way output (the model may
  predict a class absent from PlantDoc), and on the subset of classes whose mapping is exact.
- **Ablations** of MobileNetV1, three seeds each: no augmentation; frozen backbone (the
  original set-up); width multipliers 0.75 and 0.5. Differences from the main model are
  tested with Welch's t-test over seeds.

### 4.3 Explainability

For seed-42 models we compute Grad-CAM [12] at the last convolutional
layer on 185 clean-test originals (5 per class, where an upstream leaf segmentation exists).
Using the PlantVillage authors' segmentation masks we measure (i) the **leaf ratio**, the
share of Grad-CAM mass that falls on the leaf divided by the share of the image that is leaf
(1 means no preference), and (ii)
accuracy when the image is reduced to **the leaf only** (background grey), **the background
only** (dilated leaf mask grey), or **a 16-pixel border strip only**.

### 4.4 Efficiency

Seed-42 models are converted to TensorFlow Lite as float32, dynamic-range (int8 weights) and
full INT8 (int8 weights and activations, calibrated on 200 training images), and to
TensorFlow.js. We measure file size, median CPU latency (Apple M3 Pro, batch 1, 4 threads,
50 runs after 10 warm-ups), accuracy on 746 leak-free test images (up to 20 per class) and
agreement with the original Keras model.

## 5. Results

### 5.1 Reproduction

Source: `docs/figures/reproduction/paper_vs_reproduced.md` (seed 42, full-epoch schedule,
paper's validation split).

| Model | Metric | Paper | Reproduced | Difference |
|---|---|---|---|---|
| CNN (sigmoid) | train accuracy | 97.11 | 92.49 | −4.62 pp |
| | validation accuracy | 90.25 | 84.58 | −5.67 pp |
| | validation loss | 0.3605 | 0.5527 | +0.1922 |
| MobileNet (frozen) | train accuracy | 93.48 | 92.15 | −1.33 pp |
| | validation accuracy | 95.47 | 94.88 | −0.59 pp |
| | validation loss | 0.1419 | 0.1537 | +0.0118 |
| | validation macro-F1 | 95.00 | 94.89 | |

MobileNet is reproduced within 1.4 pp on every reported number. The CNN is reproduced only
partly. The most likely cause is stronger augmentation in our assumptions than in the
original, since our model fits the training data less tightly; single-run variation is
another (validation accuracy moved by up to 4.4 pp between epochs). The 100-step reading of
the schedule fits the paper's curves far worse (validation accuracy 45.67% for the CNN) and
is kept as a documented negative result.

![Training curves of the reproduction](figures/reproduction/curves.png)

### 5.2 Clean split

Source: `docs/figures/phase3/main_results.md`.

| Model | Params (M) | Test acc. (%) | Test acc., leak-free (%) | Test macro-F1 (%) | Test ECE (%) |
|---|---|---|---|---|---|
| Paper CNN (softmax) | 2.43 | 88.40 ± 0.45 | 88.46 ± 0.38 | 88.39 ± 0.41 | 2.84 ± 0.20 |
| MobileNetV1 | 3.27 | 98.40 ± 0.38 | 98.26 ± 0.43 | 98.39 ± 0.38 | 0.60 ± 0.24 |
| MobileNetV2 | 2.31 | 97.43 ± 0.40 | 97.47 ± 0.43 | 97.40 ± 0.38 | 1.16 ± 0.31 |
| MobileNetV3-Small | 0.96 | 98.52 ± 0.17 | 98.45 ± 0.18 | 98.50 ± 0.17 | 0.55 ± 0.12 |
| EfficientNetB0 | 4.10 | **99.22 ± 0.09** | **99.18 ± 0.07** | **99.21 ± 0.08** | **0.32 ± 0.03** |

On held-out lab images, fine-tuned backbones reach 97.5–99.2% and are well calibrated; the
from-scratch CNN reaches 88.5%. MobileNetV3-Small matches MobileNetV1 with 3.4× fewer
parameters. Leak-free and full test accuracy agree within 0.15 pp.

**How much did leakage inflate the original numbers?** The fairest comparison is the
frozen-backbone ablation (§5.5), which matches the original MobileNet set-up apart from the
preprocessing: 93.58 ± 0.31% on the leak-free test set, against 94.88% for the reproduction
on the leaky validation set. The difference is small, about 1.3 pp, and the preprocessing
differs, so we do not claim an exact figure. Leakage is a serious flaw in the protocol, but
on this lab benchmark it is not what makes the accuracies misleading. The field shift is.

### 5.3 Field images (PlantDoc)

| Model | PlantDoc acc. (%) | PlantDoc macro-F1 (%) | Exact-match classes acc. (%) | PlantDoc ECE (%) | Lab − field gap (pp) |
|---|---|---|---|---|---|
| Paper CNN (softmax) | 7.46 ± 1.02 | 6.72 ± 1.23 | 9.28 ± 1.64 | 68.24 ± 1.59 | 81.01 ± 0.87 |
| MobileNetV1 | 16.33 ± 1.12 | 15.60 ± 0.96 | 22.23 ± 1.58 | 62.18 ± 2.25 | 81.93 ± 0.77 |
| MobileNetV2 | 15.02 ± 1.98 | 13.75 ± 1.11 | 19.06 ± 2.58 | 62.72 ± 4.07 | 82.46 ± 2.23 |
| MobileNetV3-Small | 13.84 ± 1.22 | 13.49 ± 1.02 | 15.30 ± 1.74 | 60.42 ± 2.82 | 84.60 ± 1.04 |
| EfficientNetB0 | **18.15 ± 0.58** | **17.76 ± 0.32** | 22.23 ± 1.37 | 57.43 ± 3.08 | 81.03 ± 0.60 |

Chance is 2.6%. **Every model loses 81–85 pp** between leak-free lab images and field images.
The ranking on lab images roughly carries over, but the gap does not shrink: EfficientNetB0
is best in both places and still answers 82% of field images wrongly.

![Lab versus field accuracy for every model and seed](figures/phase3/generalization.png)

**Why it fails** (`docs/figures/phase3/field_analysis.md`):

| Model | Correct crop (%) | Healthy vs diseased (%) | Predictions on 4 most-predicted classes (%) | Predictions on classes absent from PlantDoc (%) | Mean confidence, correct / wrong (%) |
|---|---|---|---|---|---|
| Paper CNN | 23.90 | 72.27 | 38.52 | 34.57 | 79.9 / 75.4 |
| MobileNetV1 | 37.48 | 76.50 | 43.23 | 26.09 | 86.0 / 77.1 |
| MobileNetV2 | 32.24 | 72.44 | 41.75 | 21.84 | 84.2 / 76.6 |
| MobileNetV3-Small | 32.79 | 75.27 | 44.31 | 33.10 | 82.4 / 72.9 |
| EfficientNetB0 | 38.74 | 71.88 | 43.49 | 24.66 | 83.6 / 73.7 |

1. **The crop itself is mostly wrong**: the best model names the right species for 39% of
   field images. Telling healthy from diseased (72–77%) barely beats always answering
   "diseased" (66.8%).
2. **Predictions collapse** onto a few classes: 39–44% of field predictions fall on four
   classes, and 22–35% on diseases that PlantDoc does not contain.
3. **The models are confidently wrong.** Wrong field answers average 73–77% confidence; ECE
   rises from at most 2.8% on lab images to 57–68%.
4. **Withholding low-confidence answers does not help.** At a 0.9 threshold EfficientNetB0
   still answers 44.9% of field images, and 23.2% of those answers are right. On lab images
   the same threshold keeps 98.4% of images at 99.8% accuracy
   (`selective_prediction.md`).

![Accuracy versus coverage for EfficientNetB0 on lab and field images](figures/phase3/selective_p3_efficientnet_b0.png)

### 5.4 What the models look at

Source: `docs/figures/phase3/explain/summary.json` (seed 42, 185 images, chance 2.6%).

| Model | Accuracy (%) | Grad-CAM leaf ratio (median) | Leaf only (%) | Background only (%) | Border strip only (%) |
|---|---|---|---|---|---|
| Paper CNN | 85.9 | 1.07 | 51.4 | 13.0 | 14.6 |
| MobileNetV1 | 97.3 | 1.46 | 89.2 | 7.6 | 6.5 |
| MobileNetV2 | 97.8 | 1.60 | 87.0 | 4.9 | 5.9 |
| MobileNetV3-Small | 98.9 | 1.75 | 81.1 | 7.0 | 10.3 |
| EfficientNetB0 | 98.9 | 1.82 | 71.9 | 8.1 | 11.9 |

Fine-tuned backbones concentrate Grad-CAM on the leaf (ratios 1.46–1.82) and on lesions in
the examples, and keep 72–89% accuracy when the background is removed. The paper's CNN barely
prefers the leaf (1.07). From the background or a border strip alone the models score 5–15%,
2–6× chance: a background cue exists but is weak for models trained on whole images (Noyan's
49% [8] is for a model *trained* on background pixels, so the numbers
measure different things). On field images, attention spreads to soil, neighbouring leaves
and watermarks.

So the models do learn leaf features on lab images, and still fail in the field. Lab-only
explanations are therefore not evidence of field reliability.

![Grad-CAM on lab test images](figures/phase3/explain/gradcam_lab.png)

![Grad-CAM on PlantDoc field images](figures/phase3/explain/gradcam_field.png)

### 5.5 Ablations (MobileNetV1)

Source: `docs/figures/phase3/ablations.md`, `ablations_welch.md`.

| Variant | Params (M) | Test acc., leak-free (%) | PlantDoc acc. (%) | Lab Δ vs main (pp), p | Field Δ vs main (pp), p |
|---|---|---|---|---|---|
| main (fine-tuned, augmentation, α = 1.0) | 3.27 | 98.26 ± 0.43 | 16.33 ± 1.12 | | |
| no augmentation | 3.27 | 99.30 ± 0.09 | 16.18 ± 2.87 | +1.04, p = 0.048 | −0.16, p = 0.94 |
| frozen backbone (original set-up) | 3.27 | 93.58 ± 0.31 | 17.48 ± 0.64 | −4.68, p = 0.0002 | +1.15, p = 0.22 |
| width 0.75 | 1.86 | 98.61 ± 0.17 | 14.38 ± 0.87 | +0.35, p = 0.29 | −1.96, p = 0.08 |
| width 0.5 | 0.85 | 98.14 ± 0.18 | 14.44 ± 1.31 | −0.12, p = 0.69 | −1.89, p = 0.13 |

With three seeds per arm and eight comparisons, only the two lab effects with p < 0.05 are
treated as findings.

- **Freezing the backbone costs 4.7 pp** on lab images. Its field accuracy is not
  significantly different.
- **The original augmentation does not help**: lab accuracy is 1.0 pp higher without it
  (borderline), and field accuracy is unchanged. Flips, rotations and brightness changes do
  not simulate the shift from lab to field photographs.
- **Narrower networks keep lab accuracy** with 1.8× and 3.8× fewer parameters; whether they
  lose about 2 pp in the field cannot be settled with three seeds.

### 5.6 Efficiency

Source: `docs/figures/phase3/efficiency.md` (seed 42; selected rows).

| Model | Format | Size (MB) | CPU latency (ms) | Accuracy (%) | Agreement with Keras (%) |
|---|---|---|---|---|---|
| Paper CNN | TFLite INT8 | 2.45 | 0.57 | 87.80 | 98.66 |
| MobileNetV1 | Keras float32 | 13.40 | 7.34 | 99.06 | 100 |
| | TFLite INT8 | 3.55 | 1.39 | 98.53 | 99.20 |
| MobileNetV1, width 0.5 | TFLite INT8 | 1.00 | 0.66 | 98.12 | 99.46 |
| MobileNetV2 | TFLite INT8 | 2.76 | 1.33 | 95.58 | 97.05 |
| MobileNetV3-Small | TFLite dynamic-range | 1.13 | 1.25 | 99.20 | 99.20 |
| | TFLite INT8 | 1.24 | 0.90 | 60.86 | 60.72 |
| EfficientNetB0 | TFLite dynamic-range | 4.60 | 7.00 | 99.46 | 99.60 |
| | TFLite INT8 | 4.96 | 2.19 | 69.84 | 69.97 |

Full INT8 post-training quantisation [14] is almost lossless for the
MobileNetV1 family (−0.54 pp at 3.8× smaller and 5.3× faster; 1.00 MB at width 0.5) but
breaks EfficientNetB0 (−29.8 pp) and MobileNetV3-Small (−38.1 pp), whose squeeze-and-
excitation blocks and swish-type activations are sensitive to activation quantisation.
Weight-only quantisation keeps both above 99%. Quantisation-aware training was not tried.

### 5.7 Closing part of the field gap (Phase 6)

Protocol, all results and deviations: [`field.md`](field.md); tables in
`docs/figures/phase6/`. The 2,557 PlantDoc images were split once, grouped by near-duplicate
(rotation- and mirror-invariant pHash distance ≤ 6 bits [15]), into field-train (1,278),
field-val (381) and field-test (898). Every choice was made on field-val; field-test was used
only to report. Forgetting was measured on 746 leak-free lab test images ("lab check").

| MobileNetV1 | Labelled field images / class | Field-test (%) | Field-test ECE (%) | Lab check (%) |
|---|---|---|---|---|
| Phase 3 model | 0 | 18.15 | 59.73 | 99.06 |
| Test-time augmentation (4 views) | 0 | 20.04 | 51.06 | 99.20 |
| AdaBN [16] (unlabelled field-train) | 0 | 19.78 ± 0.13 | 56.20 ± 0.16 | 93.16 ± 0.00 |
| Fine-tuning, 20 lab images/class replayed | 5 | 26.58 ± 1.36 | 14.72 ± 1.63 | 98.53 ± 0.82 |
| | 10 | 34.19 ± 0.59 | 14.27 ± 2.26 | 97.94 ± 0.76 |
| | 20 | 40.76 ± 0.70 | 13.01 ± 0.40 | 98.17 ± 0.43 |
| | all (≈45) | 49.33 ± 1.78 | 9.24 ± 2.86 | 96.38 ± 0.48 |
| Fine-tuning, 50 lab images/class replayed | all | 50.00 ± 0.68 | 9.91 ± 0.85 | 97.94 ± 0.47 |
| **… + test-time augmentation** | all | **53.08 ± 1.28** | **7.24 ± 0.21** | 98.26 ± 0.71 |

Without field labels, test-time augmentation and AdaBN recover only 2–4 pp, and AdaBN costs
6 pp of lab accuracy. The shift is therefore not mainly a matter of image statistics that
can be re-normalised. Labelled field photos are what helps. Accuracy rises roughly linearly
in the logarithm of their number, with no plateau at 45 per class, and calibration is
largely repaired. Mixing 50 instead of 20 lab images per class into fine-tuning keeps the
lab loss within the protocol's 2 pp limit at the same field accuracy.

The deployed model (seed 0, the best of three on field-val) scores 54.34% on field-test
(crop 73.2%, ECE 7.0%) and 97.78% on all 11,599 leak-free lab test images, against 18.15% and
98.55% for the Phase 3 model it started from. 22 of the 28 field classes improve. Five classes
get worse, each a disease that resembles another disease of the same crop; for example, most
*Corn: Cercospora / Gray leaf spot* photos are now called *Northern Leaf Blight*. Because
field-train and field-test come from the same web-collected source, these numbers are an
upper estimate of what photos from a different source would give.

### 5.8 More field data, a larger network and an independent test (Phase 7)

Protocol, all results and the overfitting checks: [`field2.md`](field2.md); tables in
`docs/figures/phase7/`. FieldPlant [17] (plantation photos from Cameroon, CC BY 4.0) gives
2,320 labelled leaf crops in seven of the 38 classes, split by photo 50/15/35. CD&S [18]
(1,020 handheld photos of corn Gray leaf spot and Northern Leaf Blight from the United States;
no licence stated) is used only as a test. Both networks were fine-tuned with the Phase 6
recipe on PlantDoc field-train alone (P), with at most 100 FieldPlant crops per class added
(PF), and, because EfficientNetB0's PF runs were still improving, with up to 30 epochs
(PF-long). The method was chosen on validation only, with two rules added before any run
finished: the mean over seeds must beat the Phase 6 model, and near-ties go to the smaller
train–validation gap.

| Model (TTA, 3 seeds) | Field data | PlantDoc test (%) | FieldPlant test, balanced (%) | CD&S (%) | Lab check (%) |
|---|---|---|---|---|---|
| MobileNetV1 (Phase 6 app model, 1 seed) | PlantDoc | 54.3 | 24.9 | 60.0 | 97.99 |
| MobileNetV1 | PlantDoc + FieldPlant | 50.6 ± 1.8 | 61.8 ± 0.9 | 60.9 ± 2.0 | 97.99 ± 0.35 |
| EfficientNetB0 | PlantDoc | 58.9 ± 0.7 | 27.9 ± 1.9 | 66.6 ± 3.0 | 99.33 ± 0.13 |
| EfficientNetB0 | PlantDoc + FieldPlant | 58.8 ± 1.7 | 74.8 ± 1.3 | 71.3 ± 2.3 | 99.33 ± 0.23 |
| **EfficientNetB0** | **… longer training** | **59.9 ± 1.1** | **74.2 ± 2.7** | **68.7 ± 2.6** | 99.42 ± 0.08 |

With the same data, EfficientNetB0 is about 8 pp better than MobileNetV1 on PlantDoc test.
FieldPlant data adds little on PlantDoc but much on FieldPlant (in-source) and about 2–5 pp on
CD&S, a source never seen in training. EfficientNetB0 gets about 78% of its own unaugmented
PlantDoc training photos right against about 54% on validation; this 25-pp gap is the same
with and without FieldPlant and longer training, and test accuracy is not below validation
accuracy, so the selection itself did not overfit. The deployed seed (best on validation)
scores 60.8% on PlantDoc field-test (95% CI 57.6–64.1), 86.6% on FieldPlant test, 69.2% on
CD&S (66.7–72.2) and 99.03% on all 11,599 leak-free lab test images.

### 5.9 Three more field sources and three independent tests (Phase 8)

Protocol, data checks and all results: [`field3.md`](field3.md); tables in
`docs/figures/phase8/`. Three CC BY 4.0 datasets were added to training: GVLiD grape [19],
MLD maize [20] and an Ethiopian potato set [21], each split by near-duplicate group into
train/val/test and capped at 100 training photos per class. A fourth candidate was dropped
before training because 320 of its 830 "field" photos were near-duplicates of PlantDoc
images (311 with identical perceptual hashes).
Tomato leaves from Bangladesh [23], potato leaves from Indonesia [22] and CD&S were used only
as tests. Starting from the Phase 3 EfficientNetB0 with the Phase 7 recipe, three methods were
compared (three seeds each): the new data alone (D), plus label smoothing 0.1 and MixUp/CutMix
(DT), and plus lab leaves pasted onto leaf-free crops of FieldPlant photos (DB).

| Method (TTA, 3 seeds) | Selection (val) | PlantDoc test | Grape, bal. | CD&S | Potato (ID) | Tomato (BD) | Lab check |
|---|---|---|---|---|---|---|---|
| Phase 7 method (R) | 55.8 ± 1.7 | 59.9 ± 1.1 | 35.4 ± 3.0 | 68.7 ± 2.6 | 14.9 ± 4.6 | 5.3 ± 1.7 | 99.24 |
| D | 71.0 ± 0.6 | 58.9 ± 0.9 | 81.0 ± 1.4 | 65.5 ± 2.6 | 28.5 ± 5.3 | 4.7 ± 1.6 | 99.29 |
| **DT** | **73.9 ± 1.1** | **62.4 ± 0.2** | 81.3 ± 1.8 | 66.0 ± 1.1 | 32.0 ± 1.8 | 6.0 ± 1.8 | 99.55 |
| DB | 70.8 ± 1.8 | 58.6 ± 2.8 | 79.2 ± 3.0 | 64.1 ± 2.6 | 33.4 ± 6.5 | 5.6 ± 0.8 | 98.88 |

DT was chosen on validation and clearly beats R (by 18.1, against a seed SD of 1.7). Soft
labels raise PlantDoc by 2.5 pp without widening its train–validation gap (23.8 vs 24.7 pp)
and make confidence more honest: confident answers on field validation photos are right 95%
of the time (R: 76%). Background pasting does not help. On the Bangladeshi tomato leaves,
detached leaves on white paper, every model is right on about 5% while naming the crop
correctly for 80%, collapsing onto *Septoria leaf spot*, *Leaf Mold* and *Late blight*: a
change of camera, light and background alone breaks the model. The deployed seed scores
62.5% on PlantDoc field-test (95% CI 59.2–65.9), 64.7% on CD&S, 29.9% on the Indonesian potato
photos, 5.3% on the Bangladeshi tomato photos and 98.97% on the leak-free lab test.

## 6. Deployment

MobileNetV1 was deployed first although EfficientNetB0 is more accurate and MobileNetV3-Small
is smaller: it is the original paper's model, it quantises cleanly, and it is better than
MobileNetV3-Small on field images (16.33% vs 13.84%), which is where an app is used. After
fine-tuning on field photos, EfficientNetB0 was clearly better on all three field tests
(§5.8) and its float16 TF.js model (8.4 MB) fits in the browser, so the app now runs
EfficientNetB0, since Phase 8 the DT model (§5.9). The app averages the same four test-time
views as the evaluation; on 100 verification images the browser model gives the same top
class as Keras on all 100, also with test-time augmentation, on the WebAssembly and CPU
backends (`figures/phase8/tfjs_verify*.json`).

The application (`web/`) is a Next.js progressive web app. The model runs in the browser
with TensorFlow.js (WebGL, then WebAssembly, then CPU), so photos never leave the device and
the app works offline after the first visit. The TF.js model uses float16 weights (6.6 MB for
MobileNetV1; 8.4 MB for the EfficientNetB0 now deployed).
On 100 verification images it agrees with the Keras model on every prediction, whereas
uint8 weight quantisation agreed on only 87% and was rejected (`tfjs_verify_mnv1_*.json`).
These figures are for MobileNetV1; the EfficientNetB0 model now deployed uses float16 weights
(8.4 MB) and passes the same checks (§5.8, `field2.md`).

Because §5.3 shows that confidence does not identify field errors, the app does not present
the model as a diagnosis tool. It answers "not a leaf" when too few pixels have plant colours,
"not sure" below 40% confidence and "uncertain" below 70%, shows the top three classes, and
states on every result the measured field accuracy (62% after Phase 8, 61% after Phase 7,
54% after Phase 6; 16% before).

On request the app also shows a Grad-CAM heat map, computed on the device. Automatic
differentiation is not needed: the network ends in global average pooling, inactive dropout
and a dense softmax layer, so the gradient of the class probability $p_c$ with respect to the
last feature maps $A_k$ ($H \times W$ positions) is the same at every position,

$$\frac{\partial p_c}{\partial A_k(u,v)} = \frac{p_c}{HW}\Big(W_{kc} - \sum_j p_j W_{kj}\Big),$$

which is therefore also the Grad-CAM weight $\alpha_k$. One forward pass returning the feature
maps and the probabilities, plus the dense weights already in the model file, gives the full
map. Against TensorFlow's gradient-based Grad-CAM on the float32 Keras model, the in-browser
maps (float16 model) on the same 100 images (76 lab, 24 field) have a median Pearson
correlation of 0.99997 (minimum 0.997), and the hottest of the 7 × 7 cells agrees on all 100
(`figures/phase3/tfjs_verify_gradcam.json`); for the deployed EfficientNetB0 the median
correlation is 0.999997 (`figures/phase7/tfjs_verify_gradcam.json`). A server is therefore not needed for
explanations either; the FastAPI service in `api/` remains for other clients.

## 7. Limitations

- **Residual leakage in split v1** (§3) makes per-class test scores unreliable for five
  classes; aggregate results are reported on the leak-free subset.
- **PlantDoc is small and noisy**: 2,557 images, some with watermarks, collages or likely
  wrong labels, and only 28 of 38 classes. Its absolute numbers are uncertain, but an 81-pp
  gap is far larger than this noise.
- **Three seeds** give little statistical power for differences of 1–2 pp.
- **The reproduction rests on assumptions** about unreported settings (A1–A9).
- **Accuracy on a new source is unpredictable.** The three independent tests give 65% (corn),
  30% (potato) and 5% (tomato) for the deployed model (§5.9); the other 11 crops have no
  independent test. Classes outside the five training sources rely on about 45 PlantDoc
  photos each. Leaf segmentation was not tried; pasting leaves onto field backgrounds did not
  help.
- **The deployed model fits its training photos better than new ones** (about 24 pp on
  PlantDoc, §5.9), and was still improving at its 30-epoch limit. Labelled field photos from
  many more sources, phones and settings are the clear next step.
- **Latency** was measured on a laptop CPU, not on a phone.

## 8. Conclusion

Re-examined with a grouped split, the original models' lab accuracy holds up and improves
with fine-tuning: 98.3% for MobileNetV1 and 99.2% for EfficientNetB0 on leak-free test
images. Leakage in the standard NPD split is extensive (90.3% of validation images) but
inflates lab accuracy only modestly. The decisive problem is the field: every model, from a
2.4 M-parameter CNN to EfficientNetB0, loses more than 80 pp on PlantDoc, and does so with
high confidence. Better architectures, more augmentation of the kind used here, or
explanations computed on lab images do not reveal or fix this. What does help is labelled
field data: about 45 PlantDoc photos per class triple MobileNetV1's field accuracy (18% to
53–54%) at a cost of under 1 pp in the lab, and make its confidence usable. A second field
source and a larger network raise this to about 60% on PlantDoc and 69% on corn photos from a
third, independent source; three more sources and soft-label training to 62%. But on
independent tomato leaves photographed on paper every model is right only about 5% of the
time: field accuracy is a property of the photo source, and must be measured on sources the
model has never seen. Work on PlantVillage-derived
data should report a field benchmark next to lab accuracy, and applications built on it
should say what that benchmark shows.

## Reproducibility

All code, configuration files, data manifests with SHA-256 checksums, per-run outputs and
the scripts that generate every table and figure are in the repository. Commands are in the
root `README.md`; training runs on free Kaggle GPUs through `ml/notebooks/kaggle_phase3.ipynb`.

## References

BibTeX entries for all references are in `docs/references.bib`.

[1] Ali Usman and Syed Moazam Ali. *Plant Leaf Disease Detection Using Traditional CNN and MobileNet Architecture.* Unpublished manuscript, Department of Software Engineering, University of Engineering and Technology (UET) Taxila, Pakistan.

[2] New Plant Diseases Dataset, version 2. Kaggle, 2018. https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset

[3] D. P. Hughes and M. Salathé. An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060, 2015.

[4] D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra. PlantDoc: A dataset for visual plant disease detection. *CoDS-COMAD*, pp. 249–253, 2020.

[5] S. P. Mohanty, D. P. Hughes and M. Salathé. Using deep learning for image-based plant disease detection. *Frontiers in Plant Science* 7:1419, 2016.

[6] A. G. Howard et al. MobileNets: Efficient convolutional neural networks for mobile vision applications. arXiv:1704.04861, 2017.

[7] S. Kaufman, S. Rosset, C. Perlich and O. Stitelman. Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD* 6(4):15, 2012.

[8] M. A. Noyan. Uncovering bias in the PlantVillage dataset. arXiv:2206.04374, 2022.

[9] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen. MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*, pp. 4510–4520, 2018.

[10] A. Howard et al. Searching for MobileNetV3. *ICCV*, pp. 1314–1324, 2019.

[11] M. Tan and Q. V. Le. EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, PMLR 97:6105–6114, 2019.

[12] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra. Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 2017.

[13] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger. On calibration of modern neural networks. *ICML*, PMLR 70:1321–1330, 2017.

[14] B. Jacob et al. Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR*, pp. 2704–2713, 2018.

[15] C. Zauner. Implementation and benchmarking of perceptual image hash functions. Master's thesis, Upper Austria University of Applied Sciences, 2010.

[16] Y. Li, N. Wang, J. Shi, J. Liu and X. Hou. Revisiting batch normalization for practical domain adaptation. *arXiv:1603.04779*, 2016.

[17] E. Moupojou et al. FieldPlant: A dataset of field plant images for plant disease detection and classification with deep learning. *IEEE Access*, vol. 11, 2023. doi:10.1109/ACCESS.2023.3263042.

[18] A. Ahmad, D. Saraswat, A. El Gamal and G. Johal. CD&S dataset: Handheld imagery dataset acquired under field conditions for corn disease identification and severity estimation. *arXiv:2110.12084*, 2021.

[19] GVLiD: GrapeVine Leaf identification of the Diseases. Mendeley Data, version 5, 2026. doi:10.17632/wkymf8bhcg.5.

[20] MLD: A Multi-Class Maize Leaf Disease Image Dataset from Bangladesh. Mendeley Data, version 1, 2026. doi:10.17632/3myfctrgk3.1.

[21] Potato Leaf (Healthy and Late Blight). Mendeley Data, version 2. doi:10.17632/v4w72bsts5.2.

[22] Potato Leaf Disease Dataset in Uncontrolled Environment. Mendeley Data, version 1, 2023. doi:10.17632/ptz377bwb8.1.

[23] Tomato leaf diseases. Mendeley Data, version 1, 2025. doi:10.17632/93h9p62kg4.1.
