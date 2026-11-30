"""Manifests for the Phase 8 field sources (protocol: docs/field3.md §2).

    python -m leafdx.data.phase8_data classes   # folder names found, and which are mapped
    python -m leafdx.data.phase8_data prepare   # -> manifests/phase8/, figures/phase8/

For every source in ``leafdx.data.mendeley.SOURCES``: images are labelled by their class
folder through ``resources/phase8_to_plantvillage.csv``; near-duplicate photos (D4 pHash
distance <= 6 bits) form groups; "train" sources are split 50/15/35 by group, stratified by
class (seed 42), "test" sources keep every mapped photo. Then the leakage checks of §2:
training photos close to any evaluation photo are dropped, and independent test photos close
to any training photo are dropped. In-source test sets are capped at 200 photos per class.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from leafdx.data.hashing import hashes_to_array, index_images
from leafdx.data.mendeley import SOURCES
from leafdx.data.neighbors import cross_pairs, self_pairs
from leafdx.data.split import connected_groups, stratified_group_split

MAPPING = Path("resources/phase8_to_plantvillage.csv")
OUT = Path("manifests/phase8")
FIG = Path("../docs/figures/phase8")
RATIOS = {"train": 0.50, "val": 0.15, "test": 0.35}
MAX_DIST = 6
SEED = 42
TEST_CAP = 200
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# folders never used: tomato_pk ships augmented copies of its raw photos next to them, and
# three of their class folder names equal the raw ones
EXCLUDE_DIRS = {"tomato_pk": {"Augmented Dataset"}}


def _images(data_root: Path, key: str) -> pd.DataFrame:
    root = data_root / "raw" / key
    rows = []
    for p in sorted(root.rglob("*")):
        parts = p.relative_to(root).parts
        if EXCLUDE_DIRS.get(key, set()) & set(parts):
            continue
        if p.is_file() and p.suffix.lower() in IMAGE_EXT and not p.name.startswith("."):
            rel = p.relative_to(data_root)
            rows.append({"path": str(rel), "folders": list(p.relative_to(root).parent.parts)})
    return pd.DataFrame(rows)


def _label(df: pd.DataFrame, key: str, mapping: pd.DataFrame) -> pd.DataFrame:
    """The deepest folder name with a mapping entry for this source gives the class."""
    m = mapping[mapping["source"] == key]
    to_pv = dict(zip(m["source_class"], m["plantvillage_class"], strict=True))
    match = dict(zip(m["source_class"], m["match"], strict=True))

    def find(folders: list[str]) -> str | None:
        for f in reversed(folders):
            if f in to_pv:
                return f
        return None

    df = df.assign(source_class=df["folders"].map(find))
    df = df[df["source_class"].notna()].copy()
    df["label"] = df["source_class"].map(to_pv)
    df["match"] = df["source_class"].map(match)
    df = df[df["label"] != "-"]
    return df.drop(columns="folders").reset_index(drop=True)


def _hashes(data_root: Path, paths: list[str], cache: Path) -> np.ndarray:
    idx = index_images(data_root, paths, cache=cache)
    idx = idx.set_index("path").loc[paths]
    bad = idx["error"].astype(str).str.len() > 0
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} unreadable images, e.g. {idx.index[bad][0]}")
    return hashes_to_array(idx.reset_index())


def classes(data_root: Path) -> None:
    mapping = pd.read_csv(MAPPING) if MAPPING.exists() else pd.DataFrame(columns=["source"])
    for key in SOURCES:
        df = _images(data_root, key)
        if df.empty:
            print(key, "not downloaded")
            continue
        mapped = set(mapping.loc[mapping["source"] == key, "source_class"])
        counts = df["folders"].map(lambda f: "/".join(f)).value_counts().sort_index()
        print(f"== {key}: {len(df)} images")
        for folder, n in counts.items():
            name = folder.split("/")[-1] if folder else ""
            print(f"  {'mapped ' if name in mapped else 'unmapped'} {n:6d}  {folder}")


def _existing_eval(data_root: Path) -> dict[str, tuple[list[str], np.ndarray]]:
    """Hashes of the evaluation photos of earlier phases (and the clean lab train split, the
    source of lab replay), from the cached indexes."""

    def from_index(cache: Path, paths: list[str], key: str = "path") -> np.ndarray:
        idx = pd.read_csv(cache, dtype=str, keep_default_na=False).set_index(key)
        return hashes_to_array(idx.loc[paths].reset_index())

    out = {}
    pd_idx = Path("data/cache/index_plantdoc.csv")
    for split in ("train", "val", "test"):
        paths = pd.read_csv(f"manifests/field_split/{split}.csv")["path"].tolist()
        out[f"plantdoc_{split}"] = (paths, from_index(pd_idx, paths))
    fp_idx = Path("data/cache/index_fieldplant.csv")
    for split in ("train", "val", "test"):
        photos = sorted(pd.read_csv(f"manifests/fieldplant/{split}.csv")["source_image"].unique())
        out[f"fieldplant_{split}"] = (photos, from_index(fp_idx, photos))
    npd_idx = Path("data/cache/index_npd.csv")
    test = pd.read_csv("manifests/clean_split/test.csv")
    links = pd.read_csv("manifests/clean_split/test_links_corrected.csv")
    test = test.merge(links[["path", "linked_any"]], on="path")
    lab_test = test.loc[~test["linked_any"], "path"].tolist()
    out["lab_test_leak_free"] = (lab_test, from_index(npd_idx, lab_test))
    lab_train = pd.read_csv("manifests/clean_split/train.csv")["path"].tolist()
    out["lab_train"] = (lab_train, from_index(npd_idx, lab_train))
    cds = pd.read_csv("manifests/cds/all.csv")["path"].tolist()
    out["cds"] = (cds, _hashes(data_root, cds, Path("data/cache/index_cds.csv")))
    return out


def _near(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean per row of ``a``: within MAX_DIST of any row of ``b``."""
    hit = np.zeros(len(a), bool)
    if len(a) and len(b):
        hit[cross_pairs(a, b, MAX_DIST)["i"].unique()] = True
    return hit


def prepare(data_root: Path) -> None:
    mapping = pd.read_csv(MAPPING)
    frames: dict[str, pd.DataFrame] = {}
    hashes: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}
    for key, (_, _, role) in SOURCES.items():
        df = _label(_images(data_root, key), key, mapping)
        h = _hashes(data_root, df["path"].tolist(), Path(f"data/cache/index_p8_{key}.csv"))
        pairs = self_pairs(h, MAX_DIST)
        group = connected_groups(len(df), [(pairs["i"].to_numpy(), pairs["j"].to_numpy())])
        df["group"] = group
        df["split"] = (
            stratified_group_split(df["label"], df["group"], RATIOS, SEED)
            if role == "train"
            else "test_only"
        )
        frames[key], hashes[key] = df, h
        summary[key] = {
            "role": role,
            "n_mapped": len(df),
            "n_groups": int(df["group"].nunique()),
            "n_near_duplicate_pairs": len(pairs),
        }

    prior = _existing_eval(data_root)
    eval_h = [v[1] for k, v in prior.items() if not k.endswith("_train") and k != "lab_train"]
    eval_h += [
        hashes[k][frames[k]["split"].isin(["val", "test", "test_only"]).to_numpy()] for k in frames
    ]
    all_eval = np.concatenate(eval_h)
    # 1. training photos close to any evaluation photo are dropped
    for key, df in frames.items():
        tr = (df["split"] == "train").to_numpy()
        drop = np.zeros(len(df), bool)
        drop[np.flatnonzero(tr)] = _near(hashes[key][tr], all_eval)
        frames[key] = df[~drop].reset_index(drop=True)
        hashes[key] = hashes[key][~drop]
        summary[key]["train_dropped_near_eval"] = int(drop.sum())
    # 2. validation and test photos (of every source) close to any training photo of any
    #    source, including PlantDoc, FieldPlant and the lab train split, are dropped
    train_h = np.concatenate(
        [prior[k][1] for k in ("plantdoc_train", "fieldplant_train", "lab_train")]
        + [hashes[k][(frames[k]["split"] == "train").to_numpy()] for k in frames]
    )
    for key, df in frames.items():
        ev = (df["split"] != "train").to_numpy()
        drop = np.zeros(len(df), bool)
        drop[np.flatnonzero(ev)] = _near(hashes[key][ev], train_h)
        frames[key] = df[~drop].reset_index(drop=True)
        hashes[key] = hashes[key][~drop]
        summary[key]["eval_dropped_near_train"] = int(drop.sum())
    # 3. photos of a new source identical or near to PlantDoc or FieldPlant photos (any split)
    #    are counted: a source copied from them would not be independent
    for key in frames:
        others = np.concatenate(
            [v[1] for k, v in prior.items() if k.startswith(("plantdoc", "fieldplant"))]
        )
        summary[key]["near_plantdoc_or_fieldplant"] = int(_near(hashes[key], others).sum())
    # 4. write manifests; in-source test sets capped per class
    rows = []
    for key, df in frames.items():
        d = OUT / key
        d.mkdir(parents=True, exist_ok=True)
        df = df.assign(source=key)
        if SOURCES[key][2] == "test":
            df.drop(columns="split").to_csv(d / "all.csv", index=False)
        else:
            for split in RATIOS:
                part = df[df["split"] == split].drop(columns="split")
                if split == "test":
                    part.to_csv(d / "test_full.csv", index=False)
                    part = (
                        part.sample(frac=1.0, random_state=0)
                        .groupby("label")
                        .head(TEST_CAP)
                        .sort_values("path")
                    )
                part.to_csv(d / f"{split}.csv", index=False)
        counts = df.groupby(["label", "split"]).size().unstack(fill_value=0)
        summary[key]["counts"] = {
            str(c): {str(k): int(v) for k, v in counts[c].items()} for c in counts.columns
        }
        for lab, r in counts.iterrows():
            rows.append({"source": key, "label": lab, **{str(c): int(r[c]) for c in counts}})
    FIG.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).fillna(0).to_csv(FIG / "data_per_class.csv", index=False)
    (FIG / "data_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "counts"} for k, v in summary.items()},
            indent=1,
        )
    )
    print(pd.DataFrame(rows).fillna(0).to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=["classes", "prepare"])
    p.add_argument("--data-root", type=Path, default=Path("data"))
    a = p.parse_args(argv)
    classes(a.data_root) if a.cmd == "classes" else prepare(a.data_root)


if __name__ == "__main__":
    main()
