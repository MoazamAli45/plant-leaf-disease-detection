"""Field-photo datasets from Mendeley Data for Phase 8 (protocol: docs/field3.md).

    python -m leafdx.data.mendeley download            # every dataset in SOURCES
    python -m leafdx.data.mendeley download grape_gvlid  # one dataset

Each file is downloaded from the public API with its published SHA-256 checked, into
``data/downloads/mendeley/<key>/<folder path>/<file>``; archives are then extracted, without
following paths outside the target directory, to ``data/raw/<key>/``. The licence of every
dataset was read from the API (``data_licence``) and is checked again at download time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://data.mendeley.com/public-api/datasets"

# key: (dataset id, version, role). Roles: "train" sources are split into train/val/test;
# "test" sources are never used for training or for any choice.
SOURCES = {
    "grape_gvlid": ("wkymf8bhcg", 5, "train"),
    "maize_mld": ("3myfctrgk3", 1, "train"),
    "potato_et": ("v4w72bsts5", 2, "train"),
    "tomato_bd": ("93h9p62kg4", 1, "test"),
    "potato_id": ("ptz377bwb8", 1, "test"),
}
# Not used: tomato_pk ("Tomato Leaf Disease Classification Dataset in Pakistan", 3mbnb82mxd v2).
# Its raw photos include exact copies of PlantDoc images (docs/field3.md §7, item 1).
ALLOWED_LICENCES = {"CC BY 4.0"}


def _get_json(url: str, tries: int = 6) -> object:
    for i in range(tries):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == tries - 1:
                raise
            time.sleep(5 * 2**i)
    raise RuntimeError("unreachable")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


CHUNK = 8 << 20


def _fetch_ranged(url: str, size: int, tmp: Path, connections: int = 16) -> None:
    """Large files: the file host (S3) serves byte ranges, and one connection is slow
    (about 0.3 MB/s), so 8 MB pieces are fetched in parallel and written at their offsets."""
    final = requests.get(url, timeout=120, allow_redirects=False).headers.get("location", url)
    with tmp.open("wb") as f:
        f.truncate(size)

    def piece(start: int) -> None:
        end = min(start + CHUNK, size) - 1
        for i in range(8):
            try:
                r = requests.get(final, headers={"Range": f"bytes={start}-{end}"}, timeout=300)
                if r.status_code != 206 or len(r.content) != end - start + 1:
                    raise requests.RequestException(f"bad range response {r.status_code}")
                with tmp.open("r+b") as f:
                    f.seek(start)
                    f.write(r.content)
                return
            except requests.RequestException:
                if i == 7:
                    raise
                time.sleep(5 * 2**i)

    with ThreadPoolExecutor(connections) as ex:
        list(ex.map(piece, range(0, size, CHUNK)))


def _fetch(url: str, dest: Path, sha256: str, tries: int = 8, size: int = 0) -> None:
    if dest.exists() and _sha256_file(dest) == sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if size > 4 * CHUNK:
        _fetch_ranged(url, size, tmp)
        if _sha256_file(tmp) != sha256:
            raise ValueError(f"checksum mismatch for {dest}")
        tmp.replace(dest)
        return
    for i in range(tries):
        try:
            with requests.get(url, timeout=600, stream=True) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if _sha256_file(tmp) != sha256:
                raise ValueError(f"checksum mismatch for {dest}")
            tmp.replace(dest)
            return
        except (requests.RequestException, ValueError):
            if i == tries - 1:
                raise
            time.sleep(min(300, 10 * 2**i))


def folder_paths(dataset: str, version: int) -> dict[str, str]:
    """folder id -> path of folder names from the dataset root ('' for the root)."""
    folders = _get_json(f"{API}/{dataset}/folders/{version}")
    by_id = {f["id"]: f for f in folders}  # type: ignore[union-attr]

    def path(fid: str | None) -> str:
        parts = []
        while fid and fid in by_id:
            parts.append(by_id[fid]["name"])
            fid = by_id[fid].get("parent_id")
        return "/".join(reversed(parts))

    return {fid: path(fid) for fid in by_id}


def _safe_extract_zip(archive: Path, out: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            target = (out / m.filename).resolve()
            if not str(target).startswith(str(out.resolve())):
                raise SystemExit(f"unsafe path in {archive}: {m.filename}")
        z.extractall(out)


def _safe_extract_rar(archive: Path, out: Path) -> None:
    """macOS bsdtar (libarchive) reads RAR; refuse absolute or parent paths first."""
    import subprocess

    names = subprocess.run(
        ["bsdtar", "-tf", str(archive)], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    if any(n.startswith("/") or ".." in Path(n).parts for n in names):
        raise SystemExit(f"unsafe path in {archive}")
    subprocess.run(["bsdtar", "-xf", str(archive), "-C", str(out)], check=True)


def download(key: str, data_root: Path, workers: int = 4) -> dict:
    dataset, version, role = SOURCES[key]
    meta = _get_json(f"{API}/{dataset}?version={version}")
    licence = (meta.get("data_licence") or {}).get("short_name")  # type: ignore[union-attr]
    if licence not in ALLOWED_LICENCES:
        raise SystemExit(f"{key}: licence {licence!r} is not allowed")
    if meta.get("version") != version:  # type: ignore[union-attr]
        raise SystemExit(f"{key}: API returned version {meta.get('version')}, expected {version}")
    paths = folder_paths(dataset, version)
    files = []
    for fid in ["root", *paths]:
        listed = _get_json(f"{API}/{dataset}/files?folder_id={fid}&version={version}")
        files += [{**x, "folder_id": None if fid == "root" else fid} for x in listed]  # type: ignore[union-attr]
    print(key, "files listed:", len(files), flush=True)
    dl = data_root / "downloads" / "mendeley" / key

    def get(f: dict) -> tuple[str, str]:
        rel = Path(paths.get(f.get("folder_id") or "", "")) / f["filename"]
        c = f["content_details"]
        _fetch(c["download_url"], dl / rel, c["sha256_hash"], size=int(c.get("size") or 0))
        return str(rel), c["sha256_hash"]

    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(get, files))
    raw = data_root / "raw" / key
    raw.mkdir(parents=True, exist_ok=True)
    for rel, _ in got:
        p = dl / rel
        if p.suffix.lower() == ".zip":
            _safe_extract_zip(p, raw)
        elif p.suffix.lower() == ".rar":
            _safe_extract_rar(p, raw)
        else:
            dest = raw / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(p.read_bytes())
    entry = {
        "source": {
            "url": f"https://data.mendeley.com/datasets/{dataset}/{version}",
            "name": meta.get("name"),  # type: ignore[union-attr]
            "license": licence,
            "doi": (meta.get("doi") or {}).get("id"),  # type: ignore[union-attr]
            "role": role,
        },
        "files": {rel: sha for rel, sha in got},
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    prov = data_root / "raw" / "PROVENANCE.json"
    p = json.loads(prov.read_text()) if prov.exists() else {}
    p[key] = {
        **entry,
        "files": f"{len(got)} files, SHA-256 in docs/figures/phase8/{key}_files.json",
    }
    prov.write_text(json.dumps(p, indent=1) + "\n")
    figs = Path("../docs/figures/phase8")
    figs.mkdir(parents=True, exist_ok=True)
    (figs / f"{key}_files.json").write_text(json.dumps(entry["files"], indent=0) + "\n")
    print(key, licence, len(got), "files ->", raw, flush=True)
    return entry


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("keys", nargs="*", default=list(SOURCES))
    d.add_argument("--data-root", type=Path, default=Path("data"))
    d.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    for k in a.keys:
        download(k, a.data_root, a.workers)


if __name__ == "__main__":
    main()
