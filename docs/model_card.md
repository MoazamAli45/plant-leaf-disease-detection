# Model card: LeafDx EfficientNetB0 (38 plant leaf disease classes)

The model served by the web app (`web/public/model/`) and the API (`api/model/`). Full
evaluation in [`report.md`](report.md), [`field.md`](field.md) and [`field2.md`](field2.md).
Every number below is copied from the generated tables cited next to it.

## Model details

| | |
|---|---|
| Developer | Syed Moazam Ali (reproduction and extension of the paper by Ali Usman and Syed Moazam Ali, [`paper.pdf`](paper.pdf)) |
| Date | November 2026, version 0.3.0 (0.2.0: MobileNetV1 fine-tuned on PlantDoc, Phase 6; 0.1.0: MobileNetV1 before field fine-tuning, Phase 3) |
| Architecture | EfficientNetB0 (Tan and Le, 2019), ImageNet-pretrained, fine-tuned end to end; head: global average pooling, dropout 0.2, dense 38 softmax. 4.10 M parameters |
| Input | RGB image resized to 224 × 224 (bilinear), values 0–255. EfficientNet preprocessing is inside the model |
| Output | probabilities over 38 classes (14 crops; diseases and healthy), order in `web/src/data/classes.json` |
| Training, stage 1 (lab) | Adam 1e-4, batch 32, up to 20 epochs, early stopping on validation loss (patience 5), mixed float16, augmentation as model layers (rotation 30°, shift, shear, zoom 0.2, brightness ±20%, flips). Config: `ml/configs/phase3/efficientnet_b0.yaml`; seed 42 of three (`ml/results/p3_efficientnet_b0/seed42/`) |
| Training, stage 2 (field) | fine-tuned on 1,668 field images (all 1,278 PlantDoc field-train photos and 390 FieldPlant leaf crops, at most 100 per class) plus 1,900 lab photos (50 per class) to limit forgetting; Adam 3e-5, batch 32, up to 30 epochs, early stopping on the pooled PlantDoc-val + FieldPlant-val loss (patience 5; best epoch 15), batch normalisation frozen, random crop / flip / colour augmentation. Protocol: [`field2.md`](field2.md); run `ml/results/p7_PF-long_p3_efficientnet_b0/seed1/` |
| Inference | the probabilities are averaged over 4 views: the photo, its mirror image, an 87.5% centre crop and its mirror image (test-time augmentation), in the browser as in the evaluation |
| Formats | Keras (`inference.keras`, float32) for the API; TensorFlow.js graph model with float16 weights (8.4 MB) for the browser |
| Licence | the weights are trained on PlantVillage-derived images (CC BY-SA 3.0), PlantDoc (CC BY 4.0) and FieldPlant (CC BY 4.0); whether weights count as an adaptation under ShareAlike is legally unsettled ([dataset card §1](dataset_card.md#1-datasets-used)). We attribute the datasets. The code licence is stated in the root `README.md` |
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
- **Field:** PlantDoc, split once into field-train (1,278), field-val (381) and field-test (898)
  with near-duplicate copies kept together (`ml/manifests/field_split/`); and FieldPlant leaf
  crops from plantation photos in Cameroon (seven classes), split by photo into train (1,159),
  val (349) and test (812) (`ml/manifests/fieldplant/`). Only the train parts are used for
  training (FieldPlant capped at 100 crops per class); the val parts chose the method, seed and
  epoch.
- **Never used for training or any choice:** CD&S, 1,020 field photos of two corn diseases from
  the United States, used as an independent test.

See the [dataset card](dataset_card.md).

## Evaluation

### Deployed model (version 0.3.0)

From `figures/phase7/deployed.json`, with the 4-view test-time augmentation the app uses
(95% bootstrap intervals from `figures/phase7/diagnostics.csv`):

| Test set | EfficientNetB0 before field fine-tuning | Previous app model (0.2.0) | **Deployed** |
|---|---|---|---|
| Field: PlantDoc field-test (898 images, 28 classes) | 19.38% | 54.34% | **60.80%** (57.6–64.1) |
| Field: FieldPlant test (812 crops, 7 classes) | 20.81% | 50.00% | **86.58%** (84.2–88.9) |
| Field: FieldPlant test, balanced accuracy | 22.64% | 24.85% | **77.32%** |
| Field, independent source: CD&S (1,020 corn photos) | 48.63% | 60.00% | **69.22%** (66.7–72.2) |
| Lab, leak-free test (11,599 images) | 99.20% (one view) | 97.78% | **99.03%** (ECE 0.46%) |

PlantDoc field-test macro-F1 57.34%, crop accuracy 77.73%, ECE 8.56%. Over three fine-tuning
seeds the method scores 59.91 ± 1.10% on PlantDoc field-test, 74.17 ± 2.73% balanced on
FieldPlant test and 68.69 ± 2.59% on CD&S. The deployed seed was the best of three on
validation, so the means are the better estimate.

Per class (`figures/phase7/per_class_deployed.md`): against the previous app model, 17 of 28
PlantDoc classes improve and 9 get worse (largest losses *Tomato: Septoria leaf spot*,
*Tomato: Leaf Mold*, *Squash: Powdery mildew*); all 7 FieldPlant classes improve. On CD&S,
*Corn: Gray leaf spot* is still often called *Northern Leaf Blight* (41% right).

**Overfitting check** ([field2.md §6.4](field2.md#64-overfitting-checks)): the model is right
on about 80% of its own (unaugmented) PlantDoc training photos and about 55% of PlantDoc
validation photos. The gap is the same with and without the extra data and longer training,
test accuracy is not below validation accuracy, and early stopping on validation loss chose
the epoch.

The TF.js float16 model agrees with Keras on the top class for all 100 verification images
(76 lab, 24 PlantDoc field-test; largest probability difference 0.007), on the WebAssembly and
CPU backends; the app's test-time augmentation agrees with the Python evaluation on all 100
(largest difference 0.004); in-browser Grad-CAM matches TensorFlow's gradient Grad-CAM with a
median correlation of 0.999997 (`figures/phase7/tfjs_verify*.json`). One view takes 28 ms
(median) with WebAssembly in Node.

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

- **Field accuracy is moderate (61% on PlantDoc field-test).** About 4 in 10 field photos get
  the wrong disease, although the crop is right for 78%. Before field fine-tuning it was 16–19%.
- **Field results are mostly in-source.** PlantDoc and FieldPlant are each tested on photos
  from the same source as their training photos. The independent test (CD&S, 69%) covers only
  two corn diseases. Photos from other phones, regions or seasons may score lower.
- **Train–validation gap.** The model fits its training photos better than new ones (about
  25 pp on PlantDoc); more labelled field photos would help most.
- **Verdict thresholds** ("not sure", "uncertain") were set from MobileNetV1's lab results
  (Phase 3) and have not been re-tuned for this model.
- **Look-alike diseases.** Diseases with similar lesions on the same crop (blights and leaf
  spots of tomato and potato; corn Gray leaf spot vs Northern Leaf Blight, which is the main
  error on the independent CD&S photos) are often confused.
- **Confidence on field photos.** Calibration error fell from 60% to 7% after field
  fine-tuning, so confidence is now informative on average, but individual confident answers
  can still be wrong.
- **Residual leakage** in split v1 affects per-class scores for *Raspberry healthy*, *Peach
  healthy*, *Apple cedar apple rust*, *Tomato mosaic virus* and *Potato healthy*
  ([experiments §2](experiments.md#2-a-correction-to-the-clean-split)).
- **Plant-colour gate.** The app's "not a leaf" check counts pixels with plant-like colours;
  green or brown non-leaf objects pass it.
- **Coverage.** 14 crops only, and PlantDoc covers only 28 of the 38 classes, so field
  performance on the other 10 is unknown, and those 10 classes saw no field photos in training.
  FieldPlant adds field photos for seven classes (four corn, three tomato).

## How the app mitigates these risks

- Verdicts: "not a leaf" (under 12% plant-coloured pixels), "not sure" (top probability under
  0.4), "uncertain" (under 0.7), otherwise the top class. The top three classes are always
  shown.
- Every result states the measured field accuracy (61% on PlantDoc field-test) and that the app is not agronomic
  advice.
- Photos are classified, and Grad-CAM heat maps computed, in the browser; they are never
  uploaded. (The separate API in `api/`, not used by the app, processes images in memory and
  does not store or log them.)

## Ethical considerations

A wrong diagnosis can lead to unnecessary pesticide use or to a disease going untreated. The
app is therefore labelled as a research demonstration and points users to local agricultural
extension services. Disease descriptions in the library (`web/src/data/diseases.json`) are
drafts with cited sources and have not been reviewed by a plant pathologist.
