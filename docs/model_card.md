# Model card: LeafDx EfficientNetB0 (38 plant leaf disease classes)

The model served by the web app (`web/public/model/`) and the API (`api/model/`). Full
evaluation in [`report.md`](report.md), [`field.md`](field.md) and [`field2.md`](field2.md).
Every number below is copied from the generated tables cited next to it.

## Model details

| | |
|---|---|
| Developer | Syed Moazam Ali (reproduction and extension of the paper by Ali Usman and Syed Moazam Ali, [`paper.pdf`](paper.pdf)) |
| Date | November 2026, version 0.4.0 (0.3.0: EfficientNetB0 fine-tuned on PlantDoc and FieldPlant, Phase 7; 0.2.0: MobileNetV1 fine-tuned on PlantDoc, Phase 6; 0.1.0: MobileNetV1 before field fine-tuning, Phase 3) |
| Architecture | EfficientNetB0 (Tan and Le, 2019), ImageNet-pretrained, fine-tuned end to end; head: global average pooling, dropout 0.2, dense 38 softmax. 4.10 M parameters |
| Input | RGB image resized to 224 × 224 (bilinear), values 0–255. EfficientNet preprocessing is inside the model |
| Output | probabilities over 38 classes (14 crops; diseases and healthy), order in `web/src/data/classes.json` |
| Training, stage 1 (lab) | Adam 1e-4, batch 32, up to 20 epochs, early stopping on validation loss (patience 5), mixed float16, augmentation as model layers (rotation 30°, shift, shear, zoom 0.2, brightness ±20%, flips). Config: `ml/configs/phase3/efficientnet_b0.yaml`; seed 42 of three (`ml/results/p3_efficientnet_b0/seed42/`) |
| Training, stage 2 (field) | fine-tuned on 2,400 field images (all 1,278 PlantDoc field-train photos, and at most 100 per class from FieldPlant (390), GVLiD grape (400), MLD maize (200) and an Ethiopian potato set (132)) plus 1,900 lab photos (50 per class) to limit forgetting; Adam 3e-5, batch 32, up to 30 epochs, early stopping on the pooled loss of all five validation sets (patience 5; best epoch 30), batch normalisation frozen, random crop / flip / colour augmentation, label smoothing 0.1 and MixUp or CutMix on every batch. Protocol: [`field3.md`](field3.md); run `ml/results/p8_DT/seed0/` |
| Inference | the probabilities are averaged over 4 views: the photo, its mirror image, an 87.5% centre crop and its mirror image (test-time augmentation), in the browser as in the evaluation |
| Formats | Keras (`inference.keras`, float32) for the API; TensorFlow.js graph model with float16 weights (8.4 MB) for the browser |
| Licence | the weights are trained on PlantVillage-derived images (CC BY-SA 3.0), PlantDoc, FieldPlant, GVLiD, MLD and the Ethiopian potato set (all CC BY 4.0); whether weights count as an adaptation under ShareAlike is legally unsettled ([dataset card §1](dataset_card.md#1-datasets-used)). We attribute the datasets. The code licence is stated in the root `README.md` |
| Citation | see the [report](report.md#references); BibTeX in [`references.bib`](references.bib) |

## Intended use

- **Intended:** research, teaching and demonstration of plant disease classification and of
  its evaluation problems (leakage, field shift).
- **Users:** students, researchers, and people curious about a leaf, who understand that the
  answer may be wrong.
- **Out of scope:** decisions about treatment, pesticide use, sale or destruction of plants;
  any crop or disease outside the 38 classes; photos that are not of a single leaf. The model
  has no "other" class and always answers one of its 38 classes.

## Training data

- **Lab:** New Plant Diseases Dataset (Kaggle, version 2), an offline-augmented re-release of
  PlantVillage: lab photos of single leaves on uniform backgrounds. Trained on the grouped
  split v1 (61,485 train / 13,185 validation images), in which augmented copies and photos of
  the same leaf are kept on the same side.
- **Field:** five labelled field sources, each split once into train/val/test with
  near-duplicate photos kept together: PlantDoc (web photos, 28 classes), FieldPlant
  (plantations in Cameroon, 7 classes), GVLiD (grape, 4 classes), MLD (maize from Bangladesh,
  Gray leaf spot and healthy) and a potato set from Ethiopia (late blight and healthy). Only
  the train parts are used for training (new sources capped at 100 photos per class); the val
  parts chose the method, seed and epoch. Training photos that nearly duplicate any evaluation
  photo were removed ([`field3.md`](field3.md) §2).
- **Never used for training or any choice:** CD&S (1,020 corn photos, USA), tomato leaves
  from Bangladesh (1,576 photos, 7 classes) and potato leaves from Indonesia (548 photos), used
  as independent tests.

See the [dataset card](dataset_card.md).

## Evaluation

### Deployed model (version 0.4.0)

From `figures/phase8/deployed.json`, with the 4-view test-time augmentation the app uses (95%
bootstrap intervals from `figures/phase8/diagnostics.csv`). Previous app model = version 0.3.0.

| Test set | Previous app model | **Deployed** | Top-3 |
|---|---|---|---|
| PlantDoc field-test (898 photos, 28 classes) | 60.8% | **62.5%** (59.2–65.9) | |
| FieldPlant test (812) | 86.6% | 85.3% (82.6–87.7) | 99.1% |
| Grape, GVLiD test (800) | 33.9% | **80.8%** (78.0–83.2) | 99.6% |
| Maize, MLD test (339) | 44.5% | **98.8%** | 99.7% |
| Potato, Ethiopia test (142) | 39.4% | **100%** | 100% |
| *Independent:* CD&S corn (1,020) | 69.2% | 64.7% (62.0–67.6) | 98.7% |
| *Independent:* potato, Indonesia (548) | 20.3% | **29.9%** (25.9–33.8) | 56.0% |
| *Independent:* tomato, Bangladesh (1,576) | 6.2% | 5.3% (4.2–6.4) | 14.9% |
| Lab, leak-free test (11,599) | 99.03% | 98.97% | |

Over three fine-tuning seeds the method scores 62.36 ± 0.19% on PlantDoc field-test, 66.0 ±
1.1% on CD&S, 32.0 ± 1.8% on the Indonesian potato photos and 6.0 ± 1.8% on the Bangladeshi
tomato photos. PlantDoc field-test macro-F1 58.1%, crop accuracy 79.4%, ECE 9.2%.

**The independent tomato result is the most important warning.** Those photos are detached
leaves on white paper taken with a phone: no field clutter, yet the model is right on 5%,
mostly calling them *Septoria leaf spot*, *Leaf Mold* or *Late blight*. It names the crop
correctly for 80%. A different camera, light and background can be enough to break it.

**Overfitting check** ([field3.md §6.4](field3.md#64-overfitting-checks)): the train–validation
gap on PlantDoc is 23.8 pp (previous model 24.7 pp); on the new sources it is 1–2 pp. Two of
three seeds were still improving at the 30-epoch limit.

The TF.js float16 model agrees with Keras on the top class for all 100 verification images
(WebAssembly and CPU; largest probability difference 0.006), the app's test-time augmentation
agrees with Python on all 100, and in-browser Grad-CAM matches TensorFlow's with a median
correlation of 0.999998 (`figures/phase8/tfjs_verify*.json`).

Per class (`figures/phase8/per_class_deployed.md`): every class of the new in-source tests
improves; on PlantDoc 12 classes improve, 9 get worse and 7 are unchanged.

Version 0.3.0 (EfficientNetB0 fine-tuned on PlantDoc and FieldPlant) is described in
[`field2.md`](field2.md) §6.

### Earlier versions: MobileNetV1

Version 0.2.0 (MobileNetV1 fine-tuned on PlantDoc, Phase 6) is described in
[`field.md`](field.md) §6 (`figures/phase6/deployed.json`). Version 0.1.0 (MobileNetV1
before field fine-tuning, Phase 3), mean ± std over three seeds (`figures/phase3/main_results.md`):

| Test set | Accuracy (%) | Macro-F1 (%) | ECE (%) |
|---|---|---|---|
| Lab, held-out test (13,171 images) | 98.40 ± 0.38 | 98.39 ± 0.38 | 0.60 ± 0.24 |
| Lab, leak-free test subset (11,599 images) | 98.26 ± 0.43 | | |
| **Field: PlantDoc (2,557 images, 28 classes)** | **16.33 ± 1.12** | 15.60 ± 0.96 | 62.18 ± 2.25 |
| Field: PlantDoc, exact-match classes | 22.23 ± 1.58 | | |

On field images (`figures/phase3/field_analysis.md`) the model names the right crop for 37.48%
of photos, and its wrong answers average 77% confidence. At a 0.9 confidence threshold it still
answers 39.5% of field images and is right on 25.1% of those
(`figures/phase3/selective_prediction.md`).

**Converted formats** (Phase 3 model, seed 42, 746 leak-free test images, `figures/phase3/efficiency.md`):
Keras 99.06%; TFLite INT8 98.53% (3.55 MB, 1.39 ms median on an Apple M3 Pro CPU). The
TF.js float16 model agrees with Keras on all of 100 verification images
(`figures/phase3/tfjs_verify_mnv1_tfjs_fp16.json`).

## Known limitations and risks

- **Field accuracy depends strongly on the source.** 62% on PlantDoc field-test, 81–100% on
  held-out photos of the sources it was trained on, but 65% on independent corn photos, 30% on
  independent potato photos and 5% on independent tomato photos. A new user's photos may be
  anywhere in this range.
- **Field results are mostly in-source.** Only three independent sources, covering corn,
  potato and tomato, were tested; the other 11 crops have no independent field test.
- **Train–validation gap.** The model fits its PlantDoc training photos better than new ones
  (about 24 pp); more labelled field photos from more sources would help most.
- **Confident answers can still be wrong.** The verdict thresholds (0.4 and 0.7) were checked
  again for this model (`figures/phase8/confidence_bands.md`): on field validation photos
  "confident" answers (58% of photos) are right 95% of the time, "uncertain" 79% and "not sure"
  33%; on the pooled test sets the model says "not sure" for 35% of photos and its confident
  answers are right 91%. The thresholds were kept.
- **Look-alike diseases.** Diseases with similar lesions on the same crop (blights and leaf
  spots of tomato and potato; corn Gray leaf spot vs Northern Leaf Blight, which is the main
  error on the independent CD&S photos) are often confused.
- **Residual leakage** in split v1 affects per-class scores for *Raspberry healthy*, *Peach
  healthy*, *Apple cedar apple rust*, *Tomato mosaic virus* and *Potato healthy*
  ([experiments §2](experiments.md#2-a-correction-to-the-clean-split)).
- **Plant-colour gate.** The app's "not a leaf" check counts pixels with plant-like colours;
  green or brown non-leaf objects pass it.
- **Coverage.** 14 crops only, and PlantDoc covers only 28 of the 38 classes, so field
  performance on the other 10 is unknown, and those 10 classes saw no field photos in training.
  FieldPlant, GVLiD, MLD and the Ethiopian potato set add field photos for 13 classes of
  corn, tomato, grape and potato.

## How the app mitigates these risks

- Verdicts: "not a leaf" (under 12% plant-coloured pixels), "not sure" (top probability under
  0.4), "uncertain" (under 0.7), otherwise the top class. The top three classes are always
  shown.
- Every result states the measured field accuracy (62% on PlantDoc field-test) and that the app is not agronomic
  advice.
- Photos are classified, and Grad-CAM heat maps computed, in the browser; they are never
  uploaded. (The separate API in `api/`, not used by the app, processes images in memory and
  does not store or log them.)

## Ethical considerations

A wrong diagnosis can lead to unnecessary pesticide use or to a disease going untreated. The
app is therefore labelled as a research demonstration and points users to local agricultural
extension services. Disease descriptions in the library (`web/src/data/diseases.json`) are
drafts with cited sources and have not been reviewed by a plant pathologist.
