"""Download the USS-Water tiles and masks into ``<dest>/images`` and ``<dest>/masks``.

The imagery is Google Earth imagery: it remains subject to Google Earth / Google Maps terms and
third-party provider rights and is NOT relicensed by the authors. Use it for research, keep the
attribution, and do not redistribute it outside those terms.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from tqdm.auto import tqdm

# TODO(release): point "default" at the archived release (Zenodo / Hugging Face) once published.
SOURCES = {
    "github": {
        "url": "https://codeload.github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/zip/refs/heads/main",
        "size": "about 1 GB",
    },
}
SOURCES["default"] = SOURCES["github"]

EXPECTED_TILES = 1481  # the paper's 1,483 minus the 2 tiles removed in December 2026
NOTICE = (
    "Imagery (c) Google and its imagery providers. USS-Water images are distributed for research use "
    "only; the authors do not relicense Google Earth imagery."
)


def _fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "usswater-downloader"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc="download") as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def _extract(zip_path: Path, dest: Path) -> dict[str, int]:
    counts = {"images": 0, "masks": 0}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            if len(parts) < 2 or parts[-2] not in counts:
                continue
            name = parts[-1]
            if name.startswith(".") or "/" in name or "\\" in name or name in ("", "..", "."):
                continue
            out = dest / parts[-2] / name  # flat folders, file name only: no path traversal
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[parts[-2]] += 1
    return counts


def fix_filenames(root: str | Path, trash: str | Path | None = None, verbose: bool = True) -> int:
    """Bring an older copy up to date: rename tiles that still have their 2024 file name (wrong state, hidden
    space) and set aside the tiles removed from the dataset.

    The renames are ``metadata.load_filename_fixes()``; each mask is renamed with its image. With ``trash``,
    a copy of every original file is saved there first, under its old name. Removed tiles
    (``metadata.load_removed_tiles()``) are moved to ``trash``, or to ``root/removed`` without it; nothing is
    deleted. Safe to run again: done tiles are skipped. Returns the number of files renamed or moved.
    """
    from .data import mask_name_for
    from .metadata import load_filename_fixes, load_removed_tiles

    root = Path(root)
    fixes = load_filename_fixes()
    todo = []
    for old, new in zip(fixes["original_filename"], fixes["filename"]):
        for sub, o, n in (("images", old, new), ("masks", mask_name_for(old), mask_name_for(new))):
            src, dst = root / sub / o, root / sub / n
            if src.exists():
                if dst.exists():
                    raise FileExistsError(f"both {src.name!r} and {dst.name!r} exist in {src.parent}")
                todo.append((sub, src, dst, True))
    aside = Path(trash) if trash is not None else root / "removed"
    for name in load_removed_tiles()["filename"]:
        for sub, n in (("images", name), ("masks", mask_name_for(name))):
            if (root / sub / n).exists():
                todo.append((sub, root / sub / n, aside / sub / n, False))
    if not todo:
        return 0
    if not os.access(root / "images", os.W_OK):
        raise PermissionError(f"{root} is read-only: copy it to a writable folder and run fix_filenames there.")
    for sub, src, dst, rename in todo:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rename and trash is not None:  # keep a copy of the original
            (Path(trash) / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, Path(trash) / sub / src.name)
        shutil.move(src, dst)
    if verbose:
        renamed = sum(rename for *_, rename in todo)
        if renamed:
            print(f"Corrected file names: {renamed} files renamed in {root}"
                  + (f" (originals copied to {trash})" if trash is not None else ""))
        if len(todo) > renamed:
            print(f"Removed tiles: {len(todo) - renamed} files of tiles with wrong masks moved to {aside}")
    return len(todo)


def download(dest: str | Path = "data/uss-water", source: str = "default", force: bool = False) -> Path:
    """Download and unpack the dataset. Skips the download if ``dest`` already has every tile."""
    dest = Path(dest)
    have = len(list((dest / "images").glob("*"))) if (dest / "images").exists() else 0
    if have >= EXPECTED_TILES and not force:
        print(f"{dest} already has {have} images; skipping download.")
        fix_filenames(dest)
        return dest
    src = SOURCES[source]
    print(f"Downloading USS-Water ({src['size']}) from {src['url']}")
    print(NOTICE)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        zpath = Path(tmp) / "uss-water.zip"
        _fetch(src["url"], zpath)
        counts = _extract(zpath, dest)
    (dest / "IMAGERY_NOTICE.txt").write_text(NOTICE + "\n")
    fix_filenames(dest)  # the 2024 release has 99 wrong or malformed file names
    print(f"Done: {counts['images']} images, {counts['masks']} masks in {dest}")
    if counts["images"] < EXPECTED_TILES:
        print(f"Warning: expected {EXPECTED_TILES} images.")
    return dest


def find_data_root(candidates=None) -> Path | None:
    """Look for an existing copy (local folder, Kaggle input, Colab drive)."""
    candidates = candidates or [
        "data/uss-water", "../data/uss-water", "/kaggle/input/uss-water", "/kaggle/input/uss-water-dataset",
        "/content/uss-water", "/content/drive/MyDrive/uss-water",
    ]
    for c in candidates:
        p = Path(c)
        if (p / "images").is_dir() and (p / "masks").is_dir():
            return p
    return None
