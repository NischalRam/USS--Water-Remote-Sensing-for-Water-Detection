"""Train/test splits.

* ``random_image_v1`` follows the paper: a random 90/10 split at image-tile level
  (stratified by category here so every category appears in the test set). The paper's
  original split list was not preserved, so this is a new, fixed, published split.
* ``site_holdout_v1`` keeps every tile from a site (same lat/lon) on one side. This is the
  stricter test the paper lists as future work: it measures transfer to unseen places.
"""

from __future__ import annotations

import random
from importlib import resources
from pathlib import Path

import pandas as pd

SPLITS = {
    "random_image_v1": "split_random_image_v1.csv",
    "site_holdout_v1": "split_site_holdout_v1.csv",
}


def _draw_pool(meta: pd.DataFrame) -> pd.DataFrame:
    """The tiles a split is drawn from: ``meta`` plus the tiles removed since the 2024 release. Drawing from
    the full 2024 list and dropping the removed tiles afterwards means that removing a tile never moves
    any other tile between train and test."""
    from .metadata import load_removed_tiles

    cols = ["filename", "category", "site_id", "tile_id"]
    gone = load_removed_tiles()
    return pd.concat([meta[cols], gone.loc[~gone["tile_id"].isin(meta["tile_id"]), cols]], ignore_index=True)


def random_image_split(meta: pd.DataFrame, test_frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    test = set()
    for _, g in _draw_pool(meta).sort_values("tile_id").groupby("category"):  # tile ids never change, names may
        names = list(g["filename"])
        rng.shuffle(names)
        test.update(names[: max(1, round(test_frac * len(names)))])
    return _frame(meta, test)


def site_holdout_split(meta: pd.DataFrame, test_frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    """Hold out whole sites, aiming for ~test_frac of each category's tiles.

    For every category, sites are shuffled and added to the test set while doing so brings the
    test count closer to the target. At least one site per category is held out and at least
    one is kept for training.
    """
    rng = random.Random(seed)
    pool = _draw_pool(meta)
    site_cat = pool.groupby("site_id")["category"].agg(lambda s: s.value_counts().index[0])
    site_size = pool.groupby("site_id").size()
    test_sites: set[int] = set()
    for cat in sorted(site_cat.unique()):
        sites = sorted(site_cat[site_cat == cat].index)
        rng.shuffle(sites)
        target = test_frac * site_size[sites].sum()
        chosen, total = [], 0
        for s in sites:
            if len(chosen) == len(sites) - 1:
                break
            if abs(total + site_size[s] - target) < abs(total - target):
                chosen.append(s)
                total += site_size[s]
        if not chosen:  # every site is bigger than the target: take the smallest
            chosen = [min(sites, key=lambda s: site_size[s])]
        test_sites.update(chosen)
    test = set(meta.loc[meta["site_id"].isin(test_sites), "filename"])
    return _frame(meta, test)


def _frame(meta: pd.DataFrame, test: set[str]) -> pd.DataFrame:
    df = meta[["filename", "category", "site_id"]].copy()
    df["split"] = ["test" if f in test else "train" for f in df["filename"]]
    return df.sort_values("filename").reset_index(drop=True)


def add_validation(split: pd.DataFrame, val_frac: float, seed: int = 0, by_site: bool = False) -> pd.DataFrame:
    """Carve a validation set out of the training rows (by tile, or by whole site)."""
    if val_frac <= 0:
        return split
    rng = random.Random(seed)
    df = split.copy()
    train = df[df["split"] == "train"]
    if by_site:
        sites = sorted(train["site_id"].unique())
        rng.shuffle(sites)
        val_sites, n = set(), 0
        for s in sites:
            if n >= val_frac * len(train):
                break
            val_sites.add(s)
            n += int((train["site_id"] == s).sum())
        val_idx = train.index[train["site_id"].isin(val_sites)]
    else:
        idx = list(train.index)
        rng.shuffle(idx)
        val_idx = idx[: max(1, round(val_frac * len(idx)))]
    df.loc[val_idx, "split"] = "val"
    return df


def load_split(name_or_path: str | Path = "random_image_v1") -> pd.DataFrame:
    """Load a shipped split by name (see ``SPLITS``) or any CSV with filename/split columns."""
    if str(name_or_path) in SPLITS:
        with resources.files("usswater.resources").joinpath(SPLITS[str(name_or_path)]).open("r", encoding="utf-8") as f:
            return pd.read_csv(f)
    return pd.read_csv(name_or_path)


def keep_available(split: pd.DataFrame, data_root: str | Path) -> pd.DataFrame:
    """Drop rows whose image is not on disk (useful with a partial download)."""
    have = {p.name for p in (Path(data_root) / "images").iterdir()}
    out = split[split["filename"].isin(have)].reset_index(drop=True)
    if len(out) < len(split):
        from .metadata import load_filename_fixes

        if have & set(load_filename_fixes()["original_filename"]):
            print(f"Note: {data_root} still has 2024 file names for some tiles. Run "
                  f"usswater.download.fix_filenames({str(data_root)!r}) once to rename them.")
    return out


def files_for(split: pd.DataFrame, subset: str) -> list[str]:
    return sorted(split.loc[split["split"] == subset, "filename"])


def describe(split: pd.DataFrame) -> pd.DataFrame:
    t = split.pivot_table(index="category", columns="split", values="filename", aggfunc="count", fill_value=0)
    t["test_%"] = (100 * t.get("test", 0) / t.sum(axis=1)).round(1)
    return t
