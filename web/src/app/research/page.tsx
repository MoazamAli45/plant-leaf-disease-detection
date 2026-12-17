import type { Metadata } from "next";

import { AccuracyChart } from "@/components/accuracy-chart";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { modelSizeMb } from "@/lib/model-info";
import {
  DEPLOYED,
  FIELD_ADAPTED,
  RESEARCH,
  type Row,
  meanSd,
  pct,
} from "@/lib/research";

export const metadata: Metadata = {
  title: "Research",
  description:
    "How LeafDx was built and evaluated: a leakage audit, a reproduction of the original paper, and lab-versus-field results.",
};

const REPO =
  "https://github.com/MoazamAli45/plant-leaf-disease-detection/blob/main";
const MODELS = [
  "Paper CNN (softmax)",
  "MobileNetV1",
  "MobileNetV2",
  "MobileNetV3-Small",
  "EfficientNetB0",
];

export default function ResearchPage() {
  const a = RESEARCH.audit;
  const main = (RESEARCH.main_results as Row[]).filter((r) =>
    MODELS.includes(r.model),
  );
  const chart = main.map((r) => ({
    model: r.model,
    lab: meanSd(r["test acc., leak-free subset (%)"]),
    field: meanSd(r["PlantDoc acc. (%)"]),
  }));
  const repro = (RESEARCH.reproduction as Row[]).filter(
    (r) =>
      r.schedule === "fullepochs" && /accuracy \(last epoch/.test(r.metric),
  );
  const field = RESEARCH.field_analysis as Row[];
  const explain = RESEARCH.explain as Record<string, Record<string, number>>;
  const eff = (RESEARCH.efficiency as Row[]).filter(
    (r) => r.model === "p3_mobilenet_v1",
  );
  const tfjs = RESEARCH.tfjs_verify as Record<
    string,
    {
      results: {
        agreement_with_keras: number;
        latency_ms_median: number;
        accuracy_test: number;
      }[];
    }
  >;
  const tfjsSize = (RESEARCH.efficiency as Row[]).filter(
    (r) => r.model === "p3_mobilenet_v1" && r.format.startsWith("TF.js"),
  );
  const gaps = main.map(
    (r) => meanSd(r["gap leak-free test - PlantDoc (pp)"]).mean,
  );
  const gapRange = `${Math.floor(Math.min(...gaps))}–${Math.ceil(Math.max(...gaps))}`;
  const mnRepro = repro.find(
    (r) => r.model === "mobilenet" && r.metric.startsWith("validation"),
  );
  const cnnRepro = repro.find(
    (r) => r.model === "cnn" && r.metric.startsWith("validation"),
  );
  const uint8Changed = tfjs.tfjs_uint8
    ? 1 - tfjs.tfjs_uint8.results[0].agreement_with_keras
    : null;
  const nExplain = Object.values(explain)[0]?.n ?? 0;
  const deployedMb = modelSizeMb();
  const fa = RESEARCH.field_adaptation as {
    results: Row[];
    split: { n_images: number; counts: Record<string, number> };
  } | null;
  const fieldRows = fieldTable(fa?.results);
  const p7 = RESEARCH.phase7 as {
    results: Row[];
    fieldplant_split: { n_crops: number };
  } | null;
  const p7Rows = phase7Table(p7?.results);
  const p8 = RESEARCH.phase8 as { results: Row[] } | null;
  const p8Rows = phase8Table(p8?.results);
  const mnv1Deployed = DEPLOYED === "MobileNetV1";

  return (
    <div className="mx-auto max-w-4xl space-y-12">
      <header className="space-y-3">
        <h1 className="text-3xl font-semibold tracking-tight">Research</h1>
        <p className="text-lg text-muted-foreground">
          LeafDx is a research project by Syed Moazam Ali (UET Taxila). It
          started from the earlier paper{" "}
          <em>
            Plant Leaf Disease Detection Using Traditional CNN and MobileNet
            Architecture
          </em>
          . This project audits its dataset, reproduces its two models, and
          tests how they and newer models behave on clean held-out data and on
          real field photos.
        </p>
        <p className="text-sm text-muted-foreground">
          Every number on this page is read from the project&apos;s result files
          (generated {RESEARCH.generated_at.slice(0, 10)}). Full write-ups:{" "}
          <a className="underline" href={`${REPO}/docs/dataset_card.md`}>
            dataset card
          </a>
          ,{" "}
          <a className="underline" href={`${REPO}/docs/reproduction.md`}>
            reproduction
          </a>
          ,{" "}
          <a className="underline" href={`${REPO}/docs/experiments.md`}>
            experiments
          </a>
          .
        </p>
      </header>

      <Section title="1. The dataset leaked">
        <p>
          The paper used the Kaggle <em>New Plant Diseases Dataset</em> (
          {a.npd_images.toLocaleString()} images, 38 classes), an
          offline-augmented copy of PlantVillage split 80/20 after augmentation.
          We traced every image to its source photo and physical leaf.
        </p>
        <Stats
          items={[
            [
              pct(a.paper_val_linked_frac),
              `of ${a.paper_val_images.toLocaleString()} validation images have a rotated/flipped copy or another photo of the same leaf in training`,
            ],
            [
              pct(a.paper_val_source_frac),
              "share an augmented copy of the same photo",
            ],
            [
              pct(a.paper_val_leaf_frac),
              "show a leaf that also appears in training",
            ],
          ]}
        />
        <p className="text-sm text-muted-foreground">
          We built a grouped 70/15/15 split (
          {Object.entries(a.clean_split_counts)
            .map(([k, v]) => `${k} ${Number(v).toLocaleString()}`)
            .join(", ")}
          ). A later check found one augmentation type our parser missed, which
          left {pct(a.clean_test_linked_frac_v1)} of its test images linked to
          training; results below use the leak-free remainder.
        </p>
      </Section>

      <Section title="2. Reproducing the paper">
        <p>
          Both models rebuilt from the paper&apos;s description and trained on
          its original split (one run each, as in the paper):
        </p>
        <SimpleTable
          head={["Model", "Metric", "Paper", "Reproduced", "Difference (pp)"]}
          rows={repro.map((r) => [
            r.model === "cnn" ? "Custom CNN" : "MobileNet",
            r.metric.replace(" (last epoch, as Keras reports)", ""),
            num(r.paper),
            num(r.reproduced),
            num(r.difference),
          ])}
        />
        <p className="text-sm text-muted-foreground">
          Validation accuracy: MobileNet differs from the paper by{" "}
          {num(mnRepro?.difference ?? "")} points, the CNN by{" "}
          {num(cnnRepro?.difference ?? "")}, plausibly because the paper does
          not state augmentation strengths or optimiser settings. These
          validation scores are inflated by the leakage above.
        </p>
      </Section>

      <Section title="3. Lab accuracy versus field accuracy">
        <p>
          Retrained on the clean split (3 seeds each) and tested on held-out lab
          photos and on {a.plantdoc_test_images.toLocaleString()} field photos
          from PlantDoc mapped to the same classes:
        </p>
        <AccuracyChart data={chart} />
        <SimpleTable
          head={[
            "Model",
            "Params (M)",
            "Lab test, leak-free (%)",
            "Field (%)",
            "Field calibration error (%)",
          ]}
          rows={main.map((r) => [
            r.model,
            r["params (M)"],
            r["test acc., leak-free subset (%)"],
            r["PlantDoc acc. (%)"],
            r["PlantDoc ECE (%)"],
          ])}
        />
        <p>
          Every model is {gapRange} points worse on field photos. Higher lab
          accuracy does not close the gap, and the models stay confident when
          they are wrong.
        </p>
      </Section>

      <Section title="4. How the models fail in the field">
        <SimpleTable
          head={[
            "Model",
            "Correct class",
            "Correct crop",
            "Healthy vs diseased",
            "Confidence when right / wrong",
          ]}
          rows={field.map((r) => [
            r.model,
            r.accuracy,
            r.crop_accuracy,
            r.healthy_vs_diseased_accuracy,
            `${r.mean_conf_correct.split(" ")[0]} / ${r.mean_conf_wrong.split(" ")[0]}`,
          ])}
        />
        <p className="text-sm text-muted-foreground">
          Percentages, mean ± std over seeds where shown. Always answering
          &quot;diseased&quot; would score{" "}
          {field[0]?.always_diseased_baseline.split(" ")[0]}% on healthy vs
          diseased.
        </p>
      </Section>

      <Section title="5. Where the models look">
        <SimpleTable
          head={[
            "Model",
            "Grad-CAM on leaf ÷ leaf area",
            "Leaf only",
            "Background only",
            "Border strip only",
          ]}
          rows={Object.entries(explain).map(([k, v]) => [
            labelFor(k),
            v.leaf_energy_ratio_median.toFixed(2),
            pct(v.leaf_only_accuracy),
            pct(v.background_only_accuracy),
            pct(v.border_only_accuracy),
          ])}
        />
        <p className="text-sm text-muted-foreground">
          {nExplain} test photos with the PlantVillage authors&apos; leaf masks;
          chance is 2.6%. Fine-tuned models focus on the leaf and its lesions; a
          weaker background signal remains. The paper&apos;s CNN barely prefers
          the leaf.
        </p>
      </Section>

      <Section title="6. The model in this app">
        <p>
          MobileNetV1 was chosen first for the browser: it generalises best to
          field photos among the small models and survives compression well.
          {!mnv1Deployed &&
            ` After fine-tuning on field photos (sections 8 and 9), ${DEPLOYED} did clearly better on field photos, so the app now runs ${DEPLOYED} (${deployedMb} MB with float16 weights). The checks below are for MobileNetV1; the deployed model passed the same checks.`}
        </p>
        <SimpleTable
          head={["Format", "Size (MB)", "CPU latency (ms)", "Accuracy (%)"]}
          rows={eff
            .filter((r) => r.cpu_latency_ms_median)
            .map((r) => [
              r.format,
              Number(r.size_mb).toFixed(2),
              Number(r.cpu_latency_ms_median).toFixed(2),
              (Number(r.accuracy) * 100).toFixed(2),
            ])}
        />
        <SimpleTable
          head={[
            "TF.js weights",
            "Size (MB)",
            "Same answer as Keras",
            "WASM latency in Node (ms)",
          ]}
          rows={["tfjs", "tfjs_fp16", "tfjs_uint8"]
            .filter((k) => tfjs[k])
            .map((k) => {
              const r = tfjs[k].results[0];
              const size =
                k === "tfjs_fp16"
                  ? mnv1Deployed
                    ? `${deployedMb} (deployed)`
                    : "–"
                  : sizeFor(tfjsSize, k);
              return [
                k.replace("tfjs_", "").replace("tfjs", "float32"),
                size,
                pct(r.agreement_with_keras),
                r.latency_ms_median.toFixed(1),
              ];
            })}
        />
        <p className="text-sm text-muted-foreground">
          uint8 weights would be smallest but change{" "}
          {uint8Changed === null ? "some" : pct(uint8Changed, 0)} of answers, so
          the app ships float16. CPU latency measured on an Apple M3 Pro;
          browser speed depends on your device.
        </p>
      </Section>

      <Section title="7. Ablations">
        {RESEARCH.ablations ? (
          <SimpleTable
            head={["Variant", "Lab test, leak-free (%)", "Field (%)"]}
            rows={(RESEARCH.ablations as Row[]).map((r) => [
              r.model,
              r["test acc., leak-free subset (%)"],
              r["PlantDoc acc. (%)"],
            ])}
          />
        ) : (
          <p className="text-muted-foreground">
            Pending: augmentation off, frozen backbone (the paper&apos;s set-up)
            and smaller width multipliers for MobileNetV1 are still training.
          </p>
        )}
      </Section>

      <Section title="8. Improving field accuracy">
        {fieldRows.length ? (
          <>
            <p>
              To learn from field photos, the{" "}
              {fa?.split.n_images.toLocaleString()} PlantDoc photos were split
              once into field-train ({fa?.split.counts.train}), field-val (
              {fa?.split.counts.val}) and field-test ({fa?.split.counts.test}),
              keeping copies of the same picture together. Methods were chosen
              on field-val; field-test was used only for the numbers below.
              Methods without field labels help little; fine-tuning on labelled
              field photos helps most.
            </p>
            <SimpleTable
              head={[
                "Model",
                "Method",
                "Labelled field photos per class",
                "Field val (%)",
                "Field test (%)",
                "Lab check (%)",
              ]}
              rows={fieldRows}
            />
            {FIELD_ADAPTED && (
              <p className="text-sm text-muted-foreground">
                This app uses {DEPLOYED} fine-tuned on{" "}
                {FIELD_ADAPTED.n_field_train.toLocaleString()} field photos
                {FIELD_ADAPTED.phase === 7
                  ? " (PlantDoc and FieldPlant, section 9)"
                  : FIELD_ADAPTED.phase === 8
                    ? " from five field datasets (section 10)"
                    : ""}
                {FIELD_ADAPTED.tta
                  ? ", averaging four views of each photo"
                  : ""}
                , chosen on field-val: {pct(FIELD_ADAPTED.field_test.accuracy)}{" "}
                on {FIELD_ADAPTED.field_test.n} held-out PlantDoc field photos
                and {pct(FIELD_ADAPTED.lab_test_leak_free.accuracy)} on{" "}
                {FIELD_ADAPTED.lab_test_leak_free.n.toLocaleString()} held-out
                lab photos.
              </p>
            )}
            <p className="text-sm text-muted-foreground">
              Protocol and full results:{" "}
              <a className="underline" href={`${REPO}/docs/field.md`}>
                field adaptation write-up
              </a>
              .
            </p>
          </>
        ) : (
          <p className="text-muted-foreground">Pending.</p>
        )}
      </Section>

      <Section title="9. More field data and a test from a new source">
        {p7Rows.length ? (
          <>
            <p>
              A second field dataset, FieldPlant (photos from plantations in
              Cameroon, CC BY 4.0), added{" "}
              {p7?.fieldplant_split.n_crops.toLocaleString()} labelled leaf
              crops for seven classes. Models were fine-tuned on PlantDoc alone
              (P) or on PlantDoc plus at most 100 FieldPlant crops per class
              (PF, and PF with longer training), three runs each. CD&amp;S, corn
              photos from the United States, was never used for training or for
              any choice: it tests the models on photos from a source they have
              not seen. All numbers average four views per photo, as the app
              does; mean ± standard deviation over three runs.
            </p>
            <SimpleTable
              head={[
                "Model",
                "Field data",
                "Selection, val (%)",
                "PlantDoc test (%)",
                "FieldPlant test, balanced (%)",
                "CD&S (%)",
                "Lab check (%)",
              ]}
              rows={p7Rows}
            />
            <p className="text-sm text-muted-foreground">
              The method was chosen on validation scores only. FieldPlant test
              photos come from the same source as its training photos; CD&amp;S
              is the independent check, and covers corn only. Protocol,
              overfitting checks and confidence intervals:{" "}
              <a className="underline" href={`${REPO}/docs/field2.md`}>
                Phase 7 write-up
              </a>
              .
            </p>
          </>
        ) : (
          <p className="text-muted-foreground">Pending.</p>
        )}
      </Section>

      <Section title="10. Three more field sources, and three independent tests">
        {p8Rows.length ? (
          <>
            <p>
              Three more field datasets (grape, maize and potato, all CC BY 4.0)
              were added to training, and two regularisers were tried. Three
              sources were kept for testing only: CD&amp;S (corn, USA), tomato
              leaves from Bangladesh and potato leaves from Indonesia. A fourth
              dataset was dropped because hundreds of its &quot;field&quot;
              photos were copies of PlantDoc images. All numbers average four
              views per photo; mean ± standard deviation over three runs; the
              method was chosen on validation photos only.
            </p>
            <SimpleTable
              head={[
                "Training",
                "Selection, val (%)",
                "PlantDoc test (%)",
                "Grape test, balanced (%)",
                "CD&S (%)",
                "Potato, Indonesia (%)",
                "Tomato, Bangladesh (%)",
                "Lab check (%)",
              ]}
              rows={p8Rows}
            />
            <p className="text-sm text-muted-foreground">
              The model in this app is the best run of the label smoothing and
              MixUp/CutMix method. It is much better on the new sources it was
              trained on, a little better on PlantDoc, and it says &quot;not
              sure&quot; more often when it is likely wrong. On the tomato
              leaves from Bangladesh, photographed on paper with a phone, every
              model is right only about 5% of the time: photos from a new source
              can still fail badly. Protocol and full results:{" "}
              <a className="underline" href={`${REPO}/docs/field3.md`}>
                Phase 8 write-up
              </a>
              .
            </p>
          </>
        ) : (
          <p className="text-muted-foreground">Pending.</p>
        )}
      </Section>
    </div>
  );
}

const P8_METHODS: Record<string, string> = {
  R: "PlantDoc + FieldPlant (previous app model's method)",
  D: "+ grape, maize and potato field photos",
  DT: "+ new photos, label smoothing and MixUp/CutMix",
  DB: "+ new photos, lab leaves on field backgrounds",
  DTB: "+ new photos, both extras",
};

function phase8Table(rows: Row[] | undefined): string[][] {
  if (!rows) return [];
  const ms = (r: Row, k: string) =>
    `${Number(r[`${k}_mean`]).toFixed(1)} ± ${Number(r[`${k}_std`]).toFixed(1)}`;
  const order = ["R", "D", "DT", "DB", "DTB"];
  return rows
    .filter((r) => r.tta === "True")
    .sort((a, b) => order.indexOf(a.method) - order.indexOf(b.method))
    .map((r) => [
      P8_METHODS[r.method] ?? r.method,
      ms(r, "selection"),
      ms(r, "pd_test_acc"),
      ms(r, "grape_gvlid_test_bal"),
      ms(r, "cds_acc"),
      ms(r, "potato_id_acc"),
      ms(r, "tomato_bd_acc"),
      ms(r, "lab_check_acc"),
    ]);
}

const P7_DATA: Record<string, string> = {
  reference: "none (before fine-tuning)",
  p6deployed: "PlantDoc (previous app model)",
  P: "PlantDoc",
  PF: "PlantDoc + FieldPlant",
  "PF-long": "PlantDoc + FieldPlant, longer training",
};

function phase7Table(rows: Row[] | undefined): string[][] {
  if (!rows) return [];
  const ms = (r: Row, k: string) => {
    const m = Number(r[`${k}_mean`]);
    const sd = Number(r[`${k}_std`]);
    return Number(r.seeds) > 1 && Number.isFinite(sd)
      ? `${m.toFixed(1)} ± ${sd.toFixed(1)}`
      : m.toFixed(1);
  };
  return rows
    .filter((r) => r.tta === "True")
    .map((r) => {
      const ref = r.run.startsWith("p7_ref_");
      const key = ref
        ? r.run.endsWith("p6deployed")
          ? "p6deployed"
          : "reference"
        : r.method;
      const model = r.run.endsWith("p6deployed")
        ? "MobileNetV1"
        : labelFor(r.model);
      return [
        model,
        P7_DATA[key] ?? key,
        ms(r, "selection"),
        ms(r, "pd_test_accuracy"),
        ms(r, "fp_test_balanced_accuracy"),
        ms(r, "cds_accuracy"),
        ms(r, "lab_check_accuracy"),
      ];
    });
}

const FIELD_METHODS: Record<string, string> = {
  base: "As trained on lab photos",
  tta: "Test-time augmentation",
  adabn: "AdaBN (unlabelled field photos)",
  ft: "Fine-tuned on field photos",
  fttta: "Fine-tuned + test-time augmentation",
};

function fieldTable(rows: Row[] | undefined): string[][] {
  if (!rows) return [];
  const keep = rows.filter(
    (r) =>
      ["p3_mobilenet_v1", "p3_efficientnet_b0"].includes(r.model) &&
      (!r.method.startsWith("ft") || Number(r.lr) === 3e-5 || r.lr === "-"),
  );
  const order = (r: Row) =>
    ["base", "tta", "adabn", "ft", "fttta"].indexOf(r.method) * 1000 +
    (r.k === "all" ? 999 : Number(r.k) || 0) +
    (r.run.includes("_replay") ? 0.5 : 0);
  const ms = (m: string, sd: string) =>
    sd && sd !== "nan" && sd !== ""
      ? `${Number(m).toFixed(1)} ± ${Number(sd).toFixed(1)}`
      : Number(m).toFixed(1);
  return keep
    .sort((a, b) => a.model.localeCompare(b.model) || order(a) - order(b))
    .map((r) => [
      labelFor(r.model),
      FIELD_METHODS[r.method] +
        (r.run.includes("_replay")
          ? ` (${r.run.split("_replay")[1]} lab photos/class mixed in)`
          : ""),
      r.method.startsWith("ft")
        ? String(r.k)
        : r.method === "adabn"
          ? "0 (unlabelled)"
          : "0",
      ms(r.field_val_acc_mean, r.field_val_acc_std),
      ms(r.field_test_acc_mean, r.field_test_acc_std),
      ms(r.lab_check_acc_mean, r.lab_check_acc_std),
    ]);
}

function labelFor(key: string): string {
  return (
    (
      {
        p3_cnn_softmax: "Paper CNN (softmax)",
        p3_mobilenet_v1: "MobileNetV1",
        p3_mobilenet_v2: "MobileNetV2",
        p3_mobilenet_v3_small: "MobileNetV3-Small",
        p3_efficientnet_b0: "EfficientNetB0",
      } as Record<string, string>
    )[key] ?? key
  );
}

function sizeFor(rows: Row[], key: string): string {
  const fmt = key === "tfjs_uint8" ? "TF.js uint8 weights" : "TF.js float32";
  const r = rows.find((x) => x.format === fmt);
  return r ? Number(r.size_mb).toFixed(1) : "–";
}

function num(v: string): string {
  if (!v) return "–";
  const n = Number(v);
  return Number.isFinite(n)
    ? Math.abs(n) < 1
      ? (n * 100).toFixed(2)
      : n.toFixed(2)
    : v;
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-4">
      <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
      {children}
    </section>
  );
}

function Stats({ items }: { items: [string, string][] }) {
  return (
    <div className="grid gap-3 sm:grid-cols-3">
      {items.map(([v, l]) => (
        <Card key={l}>
          <CardHeader className="pb-1">
            <CardTitle className="text-2xl tabular-nums">{v}</CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-muted-foreground">
            {l}
          </CardContent>
        </Card>
      ))}
    </div>
  );
}

function SimpleTable({ head, rows }: { head: string[]; rows: string[][] }) {
  return (
    <div className="overflow-x-auto rounded-lg border">
      <Table>
        <TableHeader>
          <TableRow>
            {head.map((h) => (
              <TableHead key={h}>{h}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r, i) => (
            <TableRow key={i}>
              {r.map((c, j) => (
                <TableCell
                  key={j}
                  className={j === 0 ? "font-medium" : "tabular-nums"}
                >
                  {c}
                </TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}
