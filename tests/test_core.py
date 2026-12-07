import numpy as np
import pandas as pd
import pytest
import torch

from usswater.data import mask_name_for, normalize_state, parse_tile_name
from usswater.download import fix_filenames
from usswater.losses import BCEDiceLoss
from usswater.metadata import load_filename_fixes, load_metadata, load_removed_tiles
from usswater.metrics import MetricAccumulator
from usswater.models import MODEL_NAMES, build_model, count_parameters
from usswater.predict import _starts, predict_large_scene, predict_patches
from usswater.splits import load_split, random_image_split, site_holdout_split


# ---------------------------------------------------------------- file names

@pytest.mark.parametrize(
    "name, state, category, tid",
    [
        ("43.5617272541,-124.2125971787_Oregon_Ocean_270.jpg", "Oregon", "ocean_coastal", 270),
        ("44.0370815,-71.674358_NewHampshire_Lagoon_841_mask.jpg", "New Hampshire", "lagoon", 841),
        ("47.45,-120.31_\xa0Washington_River_473.jpg", "Washington", "river", 473),
        ("38.4,-77.7_Virginia-Virginia_Pond_542.jpg", "Virginia", "pond", 542),
        ("44.58,-73.41_New-York_Lake_1313.jpg", "New York", "lake", 1313),
    ],
)
def test_parse_tile_name(name, state, category, tid):
    t = parse_tile_name(name)
    assert (t.state, t.category, t.tile_id) == (state, category, tid)


def test_normalize_state():
    assert normalize_state(" North-Carolina ") == "North Carolina"


# ---------------------------------------------------------------- shipped tables

def test_metadata_matches_paper():
    m = load_metadata()
    paper = {"lake": 256, "pond": 255, "creek": 240, "harbor_shipyard": 230,
             "river": 217, "ocean_coastal": 152, "lagoon": 133}  # paper Table 3, 1,483 tiles
    removed = load_removed_tiles()
    assert len(removed) == 2 and not set(removed.tile_id) & set(m.tile_id)
    gone = removed.category.value_counts()
    assert m["category"].value_counts().to_dict() == {c: n - gone.get(c, 0) for c, n in paper.items()}
    assert len(m) == 1481 and m.site_id.nunique() == 146
    assert abs(m["total_pixels"].sum() / 1e9 - 1.48) < 0.01  # ~1.48 billion labelled pixels


def test_filename_fixes():
    m = load_metadata().fillna({"issues": "", "fix": ""})
    assert m.filename.is_unique and not m.filename.str.contains("\xa0").any()
    assert all(parse_tile_name(f).state == s for f, s in zip(m.filename, m.state))  # names match official states
    assert m.state.nunique() == 41
    renamed = m[m.filename != m.original_filename]
    assert len(renamed) == 99 and (renamed.fix != "").all() and (m.fix != "").sum() == 99
    old_state = renamed.original_filename.map(lambda f: parse_tile_name(f).state)
    wrong = renamed[old_state != renamed.state]
    assert len(wrong) == 74 and wrong.site_id.nunique() == 10
    assert pd.Series(1, index=pd.MultiIndex.from_arrays([old_state[wrong.index], wrong.state])).groupby(
        level=[0, 1]).size().to_dict() == {
        ("Mississippi", "Illinois"): 22, ("New Mexico", "Alabama"): 51, ("Virginia", "North Carolina"): 1,
    }
    assert renamed.original_filename.str.contains("\xa0").sum() == 25
    fixes = load_filename_fixes()
    assert set(zip(fixes.original_filename, fixes.filename)) == set(zip(renamed.original_filename, renamed.filename))
    assert (m.issues != "").sum() == 8  # 2 correctly empty masks + 6 odd sizes, kept as they are


def test_fix_filenames(tmp_path):
    fixes = load_filename_fixes()
    pick = pd.concat([fixes[fixes.fix.str.startswith("state")].head(1), fixes[fixes.fix.str.startswith("hidden")].head(1)])
    root, trash = tmp_path / "data", tmp_path / "trash"
    for sub in ("images", "masks"):
        (root / sub).mkdir(parents=True)
    keep = "21.28535546435442,-157.84164433323343_Hawaii_Harbor_1123.jpg"
    gone = load_removed_tiles().filename.iloc[0]
    for name in [*pick.original_filename, keep, gone]:
        (root / "images" / name).write_bytes(b"img " + name.encode())
        (root / "masks" / mask_name_for(name)).write_bytes(b"mask " + name.encode())
    assert fix_filenames(root, trash, verbose=False) == 6
    assert not (root / "images" / gone).exists() and (trash / "masks" / mask_name_for(gone)).exists()
    for old, new in zip(pick.original_filename, pick.filename):
        assert (root / "images" / new).read_bytes() == b"img " + old.encode()
        assert (root / "masks" / mask_name_for(new)).read_bytes() == b"mask " + old.encode()
        assert not (root / "images" / old).exists()
        assert (trash / "images" / old).exists() and (trash / "masks" / mask_name_for(old)).exists()
    assert (root / "images" / keep).exists()
    assert fix_filenames(root, verbose=False) == 0  # already fixed: nothing to do


@pytest.mark.parametrize("name", ["random_image_v1", "site_holdout_v1"])
def test_splits(name):
    s = load_split(name)
    assert len(s) == 1481 and set(s["split"]) == {"train", "test"}
    assert not s.filename.isin(load_removed_tiles().filename).any()
    assert 0.09 < (s["split"] == "test").mean() < 0.13
    assert set(s.loc[s.split == "test", "category"]) == set(s["category"])
    rebuilt = {"random_image_v1": random_image_split, "site_holdout_v1": site_holdout_split}[name](load_metadata())
    pd.testing.assert_frame_equal(rebuilt, s)  # the shipped file is reproducible
    if name == "site_holdout_v1":
        train_sites = set(s.loc[s.split == "train", "site_id"])
        test_sites = set(s.loc[s.split == "test", "site_id"])
        assert not train_sites & test_sites


# ---------------------------------------------------------------- models

def test_unetplus_parameter_reduction():
    ratio = count_parameters(build_model("unetplus")) / count_parameters(build_model("unet"))
    assert 0.5 < ratio < 0.65  # paper: ~40% fewer parameters than vanilla U-Net


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_shapes(name):
    m = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        y = m(torch.randn(1, 3, 128, 128))
    assert y.shape == (1, 1, 128, 128)


def test_pretrained_registry(tmp_path):
    from usswater.predict import (DEFAULT_PRETRAINED, PRETRAINED, PRETRAINED_URLS, load_model, save_checkpoint)

    assert DEFAULT_PRETRAINED in PRETRAINED and set(PRETRAINED_URLS) == set(PRETRAINED) and len(PRETRAINED) == 13
    assert all(len(h) == 12 and int(h, 16) >= 0 for h, _ in PRETRAINED.values())
    assert all(u.endswith(f"/{n}.pt") for n, u in PRETRAINED_URLS.items())
    path = tmp_path / "last.pt"  # a path that is not a published name loads as a local checkpoint
    save_checkpoint(path, build_model("segformer_b0", pretrained=False),
                    {"model": "segformer_b0", "input_size": 64, "normalize": "imagenet", "split": "random_image_v1"})
    model, cfg = load_model(path, "cpu")
    assert cfg["model"] == "segformer_b0" and not model.training


def test_any_input_size():
    from usswater.predict import forward_padded

    m = build_model("segformer_b0", pretrained=False).eval()
    with torch.no_grad():
        y = forward_padded(m, torch.randn(1, 3, 100, 70))
    assert y.shape == (1, 1, 100, 70)


def test_loss_decreases_for_better_prediction():
    t = torch.zeros(1, 1, 8, 8)
    t[..., :4] = 1
    good, bad = (t * 2 - 1) * 5, -(t * 2 - 1) * 5
    loss = BCEDiceLoss()
    assert loss(good, t) < loss(bad, t)


# ---------------------------------------------------------------- metrics

def test_metrics_known_values():
    acc = MetricAccumulator()
    pred = np.array([[1, 1], [0, 0]])
    tgt = np.array([[1, 0], [1, 0]])
    acc.update(pred, tgt)
    s = acc.compute()
    assert s["micro_iou"] == pytest.approx(1 / 3)
    assert s["micro_precision"] == pytest.approx(0.5)
    assert s["micro_recall"] == pytest.approx(0.5)
    assert s["micro_f1"] == pytest.approx(0.5)
    # identity for one confusion matrix
    assert s["micro_f1"] == pytest.approx(2 * s["micro_iou"] / (1 + s["micro_iou"]))


# ---------------------------------------------------------------- tiling

class _Echo(torch.nn.Module):
    """'Model' whose logit is the red channel: lets tiling be checked exactly."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x[:, :1] * 10.0


def test_starts_cover_and_stay_full_size():
    assert _starts(800, 1000) == [0]
    s = _starts(2300, 1000)
    assert s == [0, 1000, 1300] and s[-1] + 1000 == 2300


def test_large_scene_matches_direct_prediction():
    rng = np.random.default_rng(0)
    img = np.zeros((2600, 2300, 3), dtype=np.uint8)
    img[..., 0] = rng.integers(0, 2, (2600, 2300)) * 255  # red channel decides water
    model = _Echo()
    kw = dict(input_size=1000, normalize="none")  # no resizing -> exact
    direct = predict_patches(model, img, patch=1000, **kw)
    tiled = predict_large_scene(model, img, block=2000, overlap=64, progress=False, **kw)
    assert tiled.shape == img.shape[:2]
    assert np.abs(direct - tiled).max() < 1e-4


# ---------------------------------------------------------------- training options

def _fake_dataset(root, n=6, size=64):
    from PIL import Image

    rng = np.random.default_rng(0)
    names = []
    for i in range(n):
        name = f"41.{i},-87.{i}_Illinois_Lake_{9000 + i}.jpg"
        img = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        mask = (img[..., 2] > 127).astype(np.uint8)
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "masks").mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(root / "images" / name)
        Image.fromarray(mask).save(root / "masks" / mask_name_for(name).replace(".jpg", ".png"))
        names.append(name)
    return names


def test_crop_and_strong_augment(tmp_path):
    from usswater.data import WaterTiles

    names = _fake_dataset(tmp_path)
    ds = WaterTiles(tmp_path, names, input_size=64, augment="strong", crop_size=32)
    b = ds[0]
    assert b["image"].shape == (3, 32, 32) and b["mask"].shape == (1, 32, 32)
    with pytest.raises(ValueError):
        WaterTiles(tmp_path, names, augment="heavy")


def test_train_resumes_and_tta(tmp_path, capsys):
    from usswater.train import TrainConfig, train

    names = _fake_dataset(tmp_path / "data")
    split = pd.DataFrame({"filename": names, "category": "lake", "site_id": range(len(names)),
                          "split": ["train"] * 4 + ["test"] * 2})
    cfg = TrainConfig(data_root=str(tmp_path / "data"), model="segformer_b0", pretrained=False, epochs=2,
                      batch_size=2, input_size=64, crop_size=32, workers=0, out_dir=str(tmp_path / "run"),
                      tta=True, augment="strong", optimizer="adamw", scheduler="cosine")
    r = train(cfg, split=split, progress=False)
    assert 0 <= r["micro_iou"] <= 1 and (tmp_path / "run" / "state.pt").exists()
    capsys.readouterr()
    train(cfg, split=split, progress=False)  # same config again: resumes after the last epoch
    assert "resuming after epoch 2" in capsys.readouterr().out
