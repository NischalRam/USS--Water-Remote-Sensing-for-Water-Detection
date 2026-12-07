"""Reading USS-Water tiles, parsing their file names, and the PyTorch dataset."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as TF

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

# Category code used in file names -> name used in the paper.
CATEGORIES = {
    "Creek": "creek",
    "Harbor": "harbor_shipyard",
    "Lagoon": "lagoon",
    "Lake": "lake",
    "Ocean": "ocean_coastal",
    "Pond": "pond",
    "River": "river",
}

# Fixes for state spellings found in the released file names.
_STATE_FIXES = {
    "NewHampshire": "New Hampshire",
    "Virginia Virginia": "Virginia",
}

_NAME_RE = re.compile(
    r"^(?P<lat>-?\d+(?:\.\d+)?)\s*,\s*(?P<lon>-?\d+(?:\.\d+)?)_"
    r"(?P<state>.+?)_(?P<category>[A-Za-z]+)_(?P<tile_id>\d+)$"
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_state(raw: str) -> str:
    """Turn a file-name state token (e.g. 'New-York', '\\xa0Washington') into a clean name."""
    s = raw.replace("\xa0", " ").replace("-", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return _STATE_FIXES.get(s, s)


@dataclass(frozen=True)
class TileName:
    lat: float
    lon: float
    state: str
    category: str
    tile_id: int


def parse_tile_name(name: str) -> TileName:
    """Parse '<lat>,<lon>_<State>_<Category>_<id>[_mask].<ext>'."""
    stem = Path(name).name
    for ext in IMAGE_EXTS:
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    if stem.endswith("_mask"):
        stem = stem[: -len("_mask")]
    m = _NAME_RE.match(stem)
    if not m:
        raise ValueError(f"Unrecognised USS-Water file name: {name!r}")
    cat = m["category"]
    if cat not in CATEGORIES:
        raise ValueError(f"Unknown category {cat!r} in {name!r}")
    return TileName(
        lat=float(m["lat"]),
        lon=float(m["lon"]),
        state=normalize_state(m["state"]),
        category=CATEGORIES[cat],
        tile_id=int(m["tile_id"]),
    )


def mask_name_for(image_name: str) -> str:
    """Mask file name for an image file name (masks are released as '<stem>_mask.jpg')."""
    stem = Path(image_name).stem
    return f"{stem}_mask.jpg"


def find_mask(mask_dir: Path, image_name: str) -> Path:
    stem = Path(image_name).stem
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        p = mask_dir / f"{stem}_mask{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No mask found for {image_name} in {mask_dir}")


def read_image(path: str | Path) -> np.ndarray:
    """Read an RGB image as uint8 HxWx3."""
    Image.MAX_IMAGE_PIXELS = None  # large case-study scenes
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def read_mask(path: str | Path) -> np.ndarray:
    """Read a binary mask as uint8 HxW with values {0, 1}.

    Released masks store water as 1 and non-water as 0. Masks saved as 0/255 are also handled.
    """
    with Image.open(path) as im:
        m = np.asarray(im.convert("L"), dtype=np.uint8)
    thresh = 0 if m.max() <= 1 else 127
    return (m > thresh).astype(np.uint8)


def to_tensor(image: np.ndarray, normalize: str = "imagenet") -> torch.Tensor:
    """uint8 HxWx3 -> float tensor 3xHxW."""
    t = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
    if normalize == "imagenet":
        t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
    elif normalize != "none":
        raise ValueError(f"normalize must be 'imagenet' or 'none', got {normalize!r}")
    return t


class WaterTiles(Dataset):
    """USS-Water tiles for training or evaluation.

    Args:
        root: folder containing ``images/`` and ``masks/``.
        filenames: image file names to use (e.g. one split from ``splits.load_split``).
        input_size: side length the model sees (the paper resizes 1000 px tiles to 512 px).
        augment: ``True``/``"paper"``: random flips, rotation up to +/-15 degrees, brightness +/-10%
            (paper settings). ``"strong"``: also random 90-degree turns and contrast / saturation / hue jitter.
        crop_size: >0: after resizing (and augmenting), take a random ``crop_size`` square. The model
            then sees the paper's pixel scale at a fraction of the compute (used for CPU training).
        keep_full_res: return the original-resolution mask too (for evaluation at 1000 px).
    """

    def __init__(
        self,
        root: str | Path,
        filenames: list[str],
        input_size: int = 512,
        augment: bool | str = False,
        normalize: str = "imagenet",
        keep_full_res: bool = False,
        crop_size: int = 0,
    ):
        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.mask_dir = self.root / "masks"
        self.filenames = list(filenames)
        self.input_size = input_size
        self.augment = augment
        self.normalize = normalize
        self.keep_full_res = keep_full_res
        self.crop_size = crop_size
        if augment not in (False, True, "paper", "strong", "none"):
            raise ValueError(f"augment must be True/False, 'paper', 'strong' or 'none', got {augment!r}")

    def __len__(self) -> int:
        return len(self.filenames)

    def load_pair(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        name = self.filenames[idx]
        image = read_image(self.image_dir / name)
        mask = read_mask(find_mask(self.mask_dir, name))
        if mask.shape != image.shape[:2]:
            mask = np.asarray(
                Image.fromarray(mask).resize((image.shape[1], image.shape[0]), Image.NEAREST)
            )
        return image, mask

    def __getitem__(self, idx: int) -> dict:
        image, mask = self.load_pair(idx)
        x = torch.from_numpy(image).permute(2, 0, 1)  # uint8 3xHxW
        y = torch.from_numpy(mask)[None]  # uint8 1xHxW
        full_mask = y.clone()

        size = [self.input_size, self.input_size]
        x = TF.resize(x, size, interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        y = TF.resize(y, size, interpolation=TF.InterpolationMode.NEAREST)

        if self.augment and self.augment != "none":
            if random.random() < 0.5:
                x, y = TF.horizontal_flip(x), TF.horizontal_flip(y)
            if random.random() < 0.5:
                x, y = TF.vertical_flip(x), TF.vertical_flip(y)
            angle = random.uniform(-15.0, 15.0)
            x = TF.rotate(x, angle, interpolation=TF.InterpolationMode.BILINEAR)
            y = TF.rotate(y, angle, interpolation=TF.InterpolationMode.NEAREST)
            x = TF.adjust_brightness(x, random.uniform(0.9, 1.1))
            if self.augment == "strong":
                k = random.randint(0, 3)
                if k:
                    x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2))
                x = TF.adjust_contrast(x, random.uniform(0.8, 1.2))
                x = TF.adjust_saturation(x, random.uniform(0.8, 1.2))
                x = TF.adjust_hue(x, random.uniform(-0.03, 0.03))

        c = self.crop_size
        if c and c < self.input_size:
            i, j = random.randint(0, self.input_size - c), random.randint(0, self.input_size - c)
            x, y = x[:, i : i + c, j : j + c], y[:, i : i + c, j : j + c]

        xf = x.float().div_(255.0)
        if self.normalize == "imagenet":
            xf = TF.normalize(xf, IMAGENET_MEAN, IMAGENET_STD)
        out = {"image": xf, "mask": y.float(), "name": self.filenames[idx]}
        if self.keep_full_res:
            out["full_mask"] = full_mask
            out["orig_size"] = torch.tensor(image.shape[:2])
        return out


def list_images(root: str | Path) -> list[str]:
    image_dir = Path(root) / "images"
    return sorted(p.name for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
