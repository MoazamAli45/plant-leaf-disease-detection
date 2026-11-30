"""Phase 8: more field sources, stronger training, three independent tests (docs/field3.md).

    python -m leafdx.field.phase8 reference              # R: Phase 7 PF-long seeds, new sets
    python -m leafdx.field.phase8 run --method D --seed 0
    python -m leafdx.field.phase8 diagnose               # train-val gaps, bootstrap intervals
    python -m leafdx.field.phase8 report                 # -> ../docs/figures/phase8/

Every model is evaluated on every validation and test set with and without test-time
augmentation; results go to results/p8_<method>/seed<s>/. Choices use validation sets only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd

from leafdx.data.classes import PLANTVILLAGE_CLASSES
from leafdx.field import data as fd
from leafdx.field.composite import backgrounds, composite
from leafdx.field.methods import finetune, load_model, predict
from leafdx.field.phase7 import balanced_accuracy, bootstrap_ci, concat, fieldplant
from leafdx.field.run import _env, evaluate

MAN = Path("manifests/phase8")
TRAIN_SOURCES = ("grape_gvlid", "maize_mld", "potato_et")  # tomato_pk dropped (field3.md §7)
TEST_SOURCES = ("tomato_bd", "potato_id")
MODEL = "p3_efficientnet_b0"
CAP = 100
REPLAY = 50
LR = 3e-5
EPOCHS, PATIENCE = 30, 5
METHODS: dict[str, dict[str, Any]] = {
    "D": {"label_smoothing": 0.0, "mix": False, "background": False},
    "DT": {"label_smoothing": 0.1, "mix": True, "background": False},
    "DB": {"label_smoothing": 0.0, "mix": False, "background": True},
    "DTB": {"label_smoothing": 0.1, "mix": True, "background": True},
}
VAL_BALANCED = ("fp_val", *(f"{k}_val" for k in TRAIN_SOURCES))
FIG = Path("../docs/figures/phase8")


def source(key: str, split: str, data_root: Path, cache: Path) -> fd.ImageSet:
    return fd.load(f"p8_{key}_{split}", pd.read_csv(MAN / key / f"{split}.csv"), data_root, cache)


def eval_sets(data_root: Path, cache: Path) -> dict[str, fd.ImageSet]:
    sets = {
        "pd_val": fd.field("val", data_root, cache),
        "pd_test": fd.field("test", data_root, cache),
        "fp_val": fieldplant("val", data_root, cache),
        "fp_test": fieldplant("test", data_root, cache),
    }
    for k in TRAIN_SOURCES:
        sets[f"{k}_val"] = source(k, "val", data_root, cache)
        sets[f"{k}_test"] = source(k, "test", data_root, cache)
    for k in TEST_SOURCES:
        sets[k] = source(k, "all", data_root, cache)
    sets["cds"] = fd.load("cds", pd.read_csv("manifests/cds/all.csv"), data_root, cache)
    sets["lab_check"] = fd.lab_check(data_root, cache)
    return sets


def crop_of(i: np.ndarray) -> np.ndarray:
    return np.array([PLANTVILLAGE_CLASSES[k].split("___")[0] for k in i])


def metrics(sets: dict[str, fd.ImageSet], probs: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, p in probs.items():
        s = sets[name.removesuffix("_tta")]
        m = evaluate(s.y, p)
        m["balanced_accuracy"] = balanced_accuracy(s.y, p)
        m["same_crop"] = float((crop_of(p.argmax(1)) == crop_of(s.y)).mean())
        out[name] = m
    for t in ("", "_tta"):
        bal = np.mean([out[f"{v}{t}"]["balanced_accuracy"] for v in VAL_BALANCED])
        out[f"selection{t}"] = 0.5 * out[f"pd_val{t}"]["accuracy"] + 0.5 * float(bal)
    return out


def evaluate_model(
    model: keras.Model, sets: dict[str, fd.ImageSet], out: Path, info: dict[str, Any]
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    probs: dict[str, np.ndarray] = {}
    for name, s in sets.items():
        for tta in (False, True):
            key = name + ("_tta" if tta else "")
            probs[key] = predict(model, s, tta=tta)
            np.savez_compressed(out / f"probs_{key}.npz", probs=probs[key], y=s.y)
    info["metrics"] = metrics(sets, probs)
    info["env"] = _env()
    (out / "metrics.json").write_text(json.dumps(info, indent=1) + "\n")
    m = info["metrics"]
    short = {
        k: round(m[f"{k}_tta"]["accuracy"] * 100, 2)
        for k in ("pd_test", "cds", "tomato_bd", "potato_id")
    }
    short["selection_tta"] = round(m["selection_tta"] * 100, 2)
    short["lab_check"] = round(m["lab_check"]["accuracy"] * 100, 2)
    print(out, short, flush=True)
    return info


def train_sets(data_root: Path, cache: Path) -> list[fd.ImageSet]:
    out = [
        fd.field("train", data_root, cache),
        fd.k_shot(fieldplant("train", data_root, cache), CAP, 0),
    ]
    out += [fd.k_shot(source(k, "train", data_root, cache), CAP, 0) for k in TRAIN_SOURCES]
    return out


def run(a: argparse.Namespace) -> None:
    cfg = METHODS[a.method]
    out = a.results / f"p8_{a.method}" / f"seed{a.seed}"
    if (out / "metrics.json").exists() and not a.overwrite:
        print("exists:", out)
        return
    sets = eval_sets(a.data_root, a.cache)
    train = train_sets(a.data_root, a.cache)
    replay = fd.lab_replay(a.data_root, a.cache, REPLAY, a.seed)
    n_pasted = 0
    if cfg["background"]:
        bgs = backgrounds(a.data_root, 600, a.seed)
        replay, n_pasted = composite(replay, bgs, 0.5, a.seed)
    val = concat("p8_val", [sets[k] for k in ("pd_val", *VAL_BALANCED)])
    model = load_model(str(a.models / "_export" / MODEL / "inference.keras"))
    t = time.time()
    fit = finetune(
        model,
        [*train, replay],
        val,
        LR,
        EPOCHS,
        PATIENCE,
        a.seed,
        label_smoothing=cfg["label_smoothing"],
        mix=cfg["mix"],
    )
    info = {
        "phase": 8,
        "method": a.method,
        "model": MODEL,
        "seed": a.seed,
        "lr": LR,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "cap": CAP,
        **cfg,
        "n_field_train": {s.name: len(s.x) for s in train},
        "n_lab_replay": len(replay.x),
        "n_replay_pasted": n_pasted,
        "train_seconds": time.time() - t,
        **fit,
    }
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    evaluate_model(model, sets, out, info)


def reference(a: argparse.Namespace) -> None:
    """R: the three Phase 7 PF-long models (seed 1 is the deployed one) on every Phase 8 set."""
    sets = eval_sets(a.data_root, a.cache)
    for s in (0, 1, 2):
        out = a.results / "p8_R" / f"seed{s}"
        if (out / "metrics.json").exists() and not a.overwrite:
            print("exists:", out)
            continue
        src = a.results / "p7_PF-long_p3_efficientnet_b0" / f"seed{s}"
        model = keras.models.load_model(src / "model.keras", compile=False)
        p7 = json.loads((src / "metrics.json").read_text())
        info = {
            "phase": 8,
            "method": "R",
            "model": MODEL,
            "seed": s,
            "source": str(src),
            "best_epoch": p7["best_epoch"],
            "epochs_run": p7["epochs_run"],
            "history": p7["history"],
        }
        evaluate_model(model, sets, out, info)


# ------------------------------------------------------------------------------ diagnostics


def diagnose(a: argparse.Namespace) -> None:
    """Train-validation gap on the run's own (unaugmented) field training images, best epoch,
    and 95% bootstrap intervals of every test score (TTA)."""
    pd_train = fd.field("train", a.data_root, a.cache)
    new_train = {
        k: fd.k_shot(source(k, "train", a.data_root, a.cache), CAP, 0) for k in TRAIN_SOURCES
    }
    tests = ["pd_test", "fp_test", *(f"{k}_test" for k in TRAIN_SOURCES), *TEST_SOURCES, "cds"]
    rows = []
    for f in sorted(a.results.glob("p8_*/seed*/metrics.json")):
        info = json.loads(f.read_text())
        m = info["metrics"]
        model = keras.models.load_model(
            f.parent / "model.keras"
            if (f.parent / "model.keras").exists()
            else Path(info["source"]) / "model.keras",
            compile=False,
        )
        row: dict[str, Any] = {
            "method": info["method"],
            "seed": info["seed"],
            "best_epoch": info["best_epoch"],
            "epochs_run": info["epochs_run"],
        }
        row["pd_train_acc"] = float((predict(model, pd_train).argmax(1) == pd_train.y).mean())
        row["gap_pd"] = row["pd_train_acc"] - m["pd_val"]["accuracy"]
        gaps = []
        for k, s in new_train.items():
            tr = balanced_accuracy(s.y, predict(model, s))
            gaps.append(tr - m[f"{k}_val"]["balanced_accuracy"])
            row[f"gap_{k}"] = gaps[-1]
        row["gap_new_mean"] = float(np.mean(gaps))
        for t in tests:
            z = np.load(f.parent / f"probs_{t}_tta.npz")
            row[f"{t}_ci_lo"], row[f"{t}_ci_hi"] = bootstrap_ci(z["y"], z["probs"])
        rows.append(row)
        print(
            row["method"],
            row["seed"],
            round(row["gap_pd"], 3),
            round(row["gap_new_mean"], 3),
            flush=True,
        )
    FIG.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FIG / "diagnostics.csv", index=False, float_format="%.4f")
    loss_curves(a.results)


def loss_curves(results: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = [m for m in ("R", *METHODS) if (results / f"p8_{m}").exists()]
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3), sharey=True)
    for ax, meth in zip(np.atleast_1d(axes), methods, strict=True):
        for f in sorted((results / f"p8_{meth}").glob("seed*/metrics.json")):
            h = json.loads(f.read_text())["history"]
            e = np.arange(1, len(h["loss"]) + 1)
            line = ax.plot(e, h["loss"], lw=1)[0]
            ax.plot(e, h["val_loss"], lw=1, ls="--", color=line.get_color())
        ax.set_title(meth)
        ax.set_xlabel("epoch")
    np.atleast_1d(axes)[0].set_ylabel("loss (solid: train, dashed: validation)")
    fig.tight_layout()
    fig.savefig(FIG / "loss_curves.png", dpi=150)


# ----------------------------------------------------------------------------------- report

REPORT_SETS = [
    "pd_test",
    "fp_test",
    *(f"{k}_test" for k in TRAIN_SOURCES),
    "cds",
    *TEST_SOURCES,
    "lab_check",
]


def collect(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(results.glob("p8_*/seed*/metrics.json")):
        info = json.loads(f.read_text())
        m = info["metrics"]
        for t in ("", "_tta"):
            r: dict[str, Any] = {
                "method": info["method"],
                "seed": info["seed"],
                "tta": bool(t),
                "selection": m[f"selection{t}"] * 100,
                "pd_val": m[f"pd_val{t}"]["accuracy"] * 100,
            }
            for s in REPORT_SETS:
                r[f"{s}_acc"] = m[f"{s}{t}"]["accuracy"] * 100
                r[f"{s}_bal"] = m[f"{s}{t}"]["balanced_accuracy"] * 100
                r[f"{s}_top3"] = m[f"{s}{t}"]["top3_accuracy"] * 100
            rows.append(r)
    return pd.DataFrame(rows)


def report(a: argparse.Namespace) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = collect(a.results)
    df.to_csv(FIG / "runs.csv", index=False, float_format="%.2f")
    g = df.groupby(["method", "tta"])
    s = (
        g.mean(numeric_only=True)
        .drop(columns="seed")
        .add_suffix("_mean")
        .join(g.std(numeric_only=True).drop(columns="seed").add_suffix("_std"))
        .join(g.size().rename("seeds"))
        .reset_index()
    )
    s.to_csv(FIG / "results.csv", index=False, float_format="%.2f")
    cols = [
        ("Selection (val)", "selection"),
        ("PlantDoc val", "pd_val"),
        ("PlantDoc test", "pd_test_acc"),
        ("FieldPlant test, bal.", "fp_test_bal"),
        *((f"{k} test, bal.", f"{k}_test_bal") for k in TRAIN_SOURCES),
        ("CD&S", "cds_acc"),
        ("tomato_bd", "tomato_bd_acc"),
        ("tomato_bd, bal.", "tomato_bd_bal"),
        ("potato_id", "potato_id_acc"),
        ("Lab check", "lab_check_acc"),
    ]
    lines = [
        "| Method | TTA | Seeds | " + " | ".join(c for c, _ in cols) + " |",
        "|" + "---|" * (3 + len(cols)),
    ]
    for _, r in s.iterrows():
        cells = [r["method"], "yes" if r["tta"] else "no", str(int(r["seeds"]))]
        cells += [f"{r[k + '_mean']:.2f} ± {r[k + '_std']:.2f}" for _, k in cols]
        lines.append("| " + " | ".join(cells) + " |")
    (FIG / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def baseline(a: argparse.Namespace) -> None:
    """The lab-only starting model (Phase 3 EfficientNetB0) on every Phase 8 set, to see what
    field fine-tuning changes on sources never trained on. Written to results/p8base/ (outside
    the p8_* runs, so it takes part in no choice)."""
    out = a.results / "p8base" / "seed0"
    if (out / "metrics.json").exists() and not a.overwrite:
        print("exists:", out)
        return
    src = a.models / "_export" / MODEL / "inference.keras"
    model = keras.models.load_model(src, compile=False)
    info = {"phase": 8, "method": "lab-only", "model": MODEL, "seed": 42, "source": str(src)}
    evaluate_model(model, eval_sets(a.data_root, a.cache), out, info)


COMPARE_TESTS = {
    "PlantDoc": "pd_test",
    "FieldPlant": "fp_test",
    "Grape (GVLiD)": "grape_gvlid_test",
    "Maize (MLD)": "maize_mld_test",
    "Potato (Ethiopia)": "potato_et_test",
    "CD&S (independent)": "cds",
    "Tomato, Bangladesh (independent)": "tomato_bd",
    "Potato, Indonesia (independent)": "potato_id",
}


def _deployed_run() -> Path:
    return Path(json.loads((FIG / "deployed.json").read_text())["run"])


def per_class(a: argparse.Namespace) -> None:
    """Per-class accuracy (TTA) of the previous app model (Phase 7, R seed 1) and the deployed
    model on every test set. Writes per_class_deployed.{csv,md}."""
    from leafdx.data.classes import display_name

    before_dir, after_dir = a.results / "p8_R" / "seed1", _deployed_run()
    rows = []
    for name, f in COMPARE_TESTS.items():
        b, d = np.load(before_dir / f"probs_{f}_tta.npz"), np.load(after_dir / f"probs_{f}_tta.npz")
        if not (b["y"] == d["y"]).all():
            raise SystemExit(f"{f}: label order differs")
        for c in np.unique(d["y"]):
            m = d["y"] == c
            rows.append(
                {
                    "test_set": name,
                    "class": display_name(PLANTVILLAGE_CLASSES[c]),
                    "n": int(m.sum()),
                    "previous_app_acc": float((b["probs"][m].argmax(1) == c).mean() * 100),
                    "deployed_acc": float((d["probs"][m].argmax(1) == c).mean() * 100),
                }
            )
    df = pd.DataFrame(rows)
    df["change_pp"] = df["deployed_acc"] - df["previous_app_acc"]
    df.to_csv(FIG / "per_class_deployed.csv", index=False, float_format="%.1f")
    lines = []
    for name, g in df.groupby("test_set", sort=False):
        better, worse = int((g["change_pp"] > 0).sum()), int((g["change_pp"] < 0).sum())
        lines += [
            f"### {name}: {better} classes better, {worse} worse, "
            f"{len(g) - better - worse} unchanged",
            "",
            "| Class | Images | Previous app model (%) | Deployed (%) | Change (pp) |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['class']} | {r['n']} | {r['previous_app_acc']:.1f} | "
            f"{r['deployed_acc']:.1f} | {r['change_pp']:+.1f} |"
            for _, r in g.sort_values("deployed_acc", ascending=False).iterrows()
        ]
        lines.append("")
    (FIG / "per_class_deployed.md").write_text("\n".join(lines))
    print("\n".join(lines))


def confidence(a: argparse.Namespace) -> None:
    """Accuracy within the app's confidence bands (>= 0.7, 0.4-0.7, < 0.4), TTA, for the
    previous app model and the deployed model, on the pooled validation sets and on the
    pooled test sets. Writes confidence_bands.{csv,md}."""
    runs = {"previous app model": a.results / "p8_R" / "seed1", "deployed": _deployed_run()}
    groups = {"validation": ("pd_val", *VAL_BALANCED), "test": tuple(COMPARE_TESTS.values())}
    rows = []
    for model, run_dir in runs.items():
        for split, files in groups.items():
            d = [np.load(run_dir / f"probs_{f}_tta.npz") for f in files]
            p = np.concatenate([x["probs"] for x in d])
            y = np.concatenate([x["y"] for x in d])
            conf, ok = p.max(1), p.argmax(1) == y
            for band, lo, hi in (
                ("confident", 0.7, 1.01),
                ("uncertain", 0.4, 0.7),
                ("not sure", 0.0, 0.4),
            ):
                m = (conf >= lo) & (conf < hi)
                rows.append(
                    {
                        "model": model,
                        "split": split,
                        "band": band,
                        "share_pct": float(m.mean() * 100),
                        "accuracy_pct": float(ok[m].mean() * 100) if m.any() else np.nan,
                        "n": int(m.sum()),
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(FIG / "confidence_bands.csv", index=False, float_format="%.1f")
    lines = ["| Model | Split | Band | Share of photos (%) | Right (%) |", "|---|---|---|---|---|"]
    lines += [
        f"| {r.model} | {r.split} | {r.band} | {r.share_pct:.1f} | {r.accuracy_pct:.1f} |"
        for r in df.itertuples()
    ]
    (FIG / "confidence_bands.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "reference", "diagnose", "report", "baseline", "per-class", "confidence"):
        s = sub.add_parser(name)
        s.add_argument("--models", type=Path, default=Path("models"))
        s.add_argument("--results", type=Path, default=Path("results"))
        s.add_argument("--data-root", type=Path, default=Path("data"))
        s.add_argument("--cache", type=Path, default=Path("data/cache/p6"))
        s.add_argument("--overwrite", action="store_true")
    sub.choices["run"].add_argument("--method", choices=list(METHODS), required=True)
    sub.choices["run"].add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    cmds = {
        "run": run,
        "reference": reference,
        "diagnose": diagnose,
        "report": report,
        "baseline": baseline,
        "per-class": per_class,
        "confidence": confidence,
    }
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
