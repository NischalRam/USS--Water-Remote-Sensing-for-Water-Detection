"""Build the per-tile metadata table (location, state, category, site, water fraction)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .data import mask_name_for, parse_tile_name, read_mask

METADATA_FILE = "uss_water_metadata.csv"
SITES_FILE = "sites.csv"  # official state/county per site (US Census Bureau geocoder)
FIXES_FILE = "filename_fixes.csv"  # file names corrected since the 2024 release
REMOVED_FILE = "removed_tiles.csv"  # tiles removed since the 2024 release (wrong masks)


def _read_resource(name: str) -> pd.DataFrame:
    with resources.files("usswater.resources").joinpath(name).open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


def load_sites() -> pd.DataFrame | None:
    try:
        return _read_resource(SITES_FILE)
    except FileNotFoundError:
        return None


def load_filename_fixes() -> pd.DataFrame:
    """The 99 renamed tiles: ``original_filename`` (2024 release) -> ``filename`` (now), and the ``fix``.

    74 had a state that does not match their coordinates (checked against US Census Bureau boundaries),
    25 had a hidden non-breaking space before 'Washington'. Mask names follow the image names.
    """
    return _read_resource(FIXES_FILE)


def load_removed_tiles() -> pd.DataFrame:
    """The 2 tiles removed in December 2026 because their masks are empty although the image shows water
    (Utah_River_1336, Florida_Creek_1410), with the ``reason``. They are not in the metadata or the splits."""
    return _read_resource(REMOVED_FILE)


# Visual review of the masks that contain no water (2026-12-03). Two more missed visible water and were
# removed from the dataset on 2026-12-06 (removed_tiles.csv).
REVIEW_NOTES = {
    "33.7853139687,-78.6295086606_South-Carolina_Ocean_3.jpg":
        "reviewed: image has no water (highway and forest), mask is correct",
    "42.9208987628,-122.1500879551_Oregon_Lake_434.jpg":
        "reviewed: image has no water (lava field with trees), mask is correct",
}


def _issues(row) -> str:
    """Problems that remain in the files (the renamed tiles are recorded in ``fix`` instead)."""
    out = []
    if row.state != row.state_in_filename:
        out.append(f"state label wrong: file name says {row.state_in_filename}, coordinates are in {row.state}")
    if "\xa0" in row.filename:
        out.append("file name contains a hidden non-breaking space")
    if row.water_pixels == 0:
        note = REVIEW_NOTES.get(row.filename)
        out.append(f"mask has no water ({note})" if note else "mask has no water")
    if (row.height, row.width) != (1000, 1000):
        out.append(f"tile is {row.height}x{row.width}, not 1000x1000")
    return "; ".join(out)


def build_metadata(root: str | Path, progress: bool = True) -> pd.DataFrame:
    """Scan ``root/masks`` and return one row per tile.

    Only the masks are needed, so this works without downloading the imagery. It works on a folder with
    the corrected file names or with the 2024 names: ``filename`` is always the corrected name and
    ``original_filename`` the 2024 one. A *site* is a unique (lat, lon) pair from the file name; tiles
    from one site are neighbouring crops around the same coordinate.

    ``state`` and ``county`` are official (``sites.csv``, US Census Bureau). ``fix`` says why a tile was
    renamed, and ``issues`` lists problems that remain (empty masks, odd sizes). Tiles in
    ``load_removed_tiles()`` are skipped if the folder still has them.
    """
    removed = set(load_removed_tiles()["tile_id"])
    fixes = load_filename_fixes()
    to_new = dict(zip(fixes["original_filename"], fixes["filename"]))
    to_old = dict(zip(fixes["filename"], fixes["original_filename"]))
    fix_of = dict(zip(fixes["filename"], fixes["fix"]))
    mask_dir = Path(root) / "masks"
    mask_files = sorted(p for p in mask_dir.iterdir() if p.stem.endswith("_mask"))
    rows = []
    for p in tqdm(mask_files, desc="masks", disable=not progress):
        on_disk = p.stem[: -len("_mask")] + ".jpg"  # released images are .jpg
        name = to_new.get(on_disk, on_disk)
        t = parse_tile_name(name)
        if t.tile_id in removed:
            continue
        m = read_mask(p)
        water = int(m.sum())
        rows.append(
            {
                "filename": name,
                "mask_filename": mask_name_for(name),
                "tile_id": t.tile_id,
                "lat": t.lat,
                "lon": t.lon,
                "state_in_filename": t.state,
                "category": t.category,
                "height": m.shape[0],
                "width": m.shape[1],
                "water_pixels": water,
                "total_pixels": int(m.size),
                "water_fraction": round(water / m.size, 6),
                "original_filename": to_old.get(name, name),
                "fix": fix_of.get(name, ""),
            }
        )
    df = pd.DataFrame(rows)
    coords = df[["lat", "lon"]].round(4).apply(tuple, axis=1)
    site_ids = {c: i for i, c in enumerate(sorted(coords.unique()))}
    df.insert(df.columns.get_loc("state_in_filename"), "site_id", coords.map(site_ids).astype(int))
    sites = load_sites()
    official = {}
    if sites is not None:
        official = dict(zip(sites[["lat", "lon"]].round(4).apply(tuple, axis=1), zip(sites["state"], sites["county"])))
    df.insert(df.columns.get_loc("state_in_filename"), "state",
              [official.get(c, (s, ""))[0] for c, s in zip(coords, df["state_in_filename"])])
    df.insert(df.columns.get_loc("state_in_filename"), "county", [official.get(c, ("", ""))[1] for c in coords])
    df.insert(df.columns.get_loc("original_filename"), "issues", df.apply(_issues, axis=1))
    return df.drop(columns="state_in_filename").sort_values("tile_id").reset_index(drop=True)


_PROBLEMS = ["wrong state label", "hidden space in file name", "mask has no water", "not 1000x1000"]


def issues_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (tile, problem): what was fixed and what was kept. Saved as reports/data_issues.csv."""
    df = df.fillna({"fix": "", "issues": "", "county": ""})
    rows = []
    for r in df.itertuples():
        found = []
        if r.fix:
            kind = "wrong state label" if r.fix.startswith("state label") else "hidden space in file name"
            found.append((kind, "fixed: file renamed", r.fix))
        for issue in filter(None, r.issues.split("; ")):
            kind = ("mask has no water" if issue.startswith("mask has no water")
                    else "not 1000x1000" if issue.startswith("tile is") else issue)
            found.append((kind, "kept as is", issue))
        for kind, status, detail in found:
            rows.append({"problem": kind, "status": status, "detail": detail, "filename": r.filename,
                         "original_filename": r.original_filename.replace("\xa0", "<NBSP>"),
                         "state": r.state, "county": r.county, "category": r.category, "site_id": r.site_id,
                         "lat": r.lat, "lon": r.lon, "height": r.height, "width": r.width,
                         "water_%": round(100 * r.water_fraction, 1)})
    out = pd.DataFrame(rows)
    rank = {k: i for i, k in enumerate(_PROBLEMS)}
    out["_rank"] = out["problem"].map(rank).fillna(len(rank))
    return out.sort_values(["_rank", "site_id", "filename"]).drop(columns="_rank").reset_index(drop=True)


def load_metadata() -> pd.DataFrame:
    """Metadata table shipped with the package (built from the released masks)."""
    return _read_resource(METADATA_FILE)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-category summary, including the water-pixel share the paper did not report."""
    g = df.groupby("category")
    out = pd.DataFrame(
        {
            "images": g.size(),
            "sites": g["site_id"].nunique(),
            "states": g["state"].nunique(),
            "labeled_pixels_M": g["total_pixels"].sum() / 1e6,
            "water_pixel_share_%": 100 * g["water_pixels"].sum() / g["total_pixels"].sum(),
            "median_tile_water_%": 100 * g["water_fraction"].median(),
        }
    )
    total = pd.DataFrame(
        {
            "images": [len(df)],
            "sites": [df["site_id"].nunique()],
            "states": [df["state"].nunique()],
            "labeled_pixels_M": [df["total_pixels"].sum() / 1e6],
            "water_pixel_share_%": [100 * df["water_pixels"].sum() / df["total_pixels"].sum()],
            "median_tile_water_%": [100 * np.median(df["water_fraction"])],
        },
        index=["total"],
    )
    return pd.concat([out, total]).round(1)
