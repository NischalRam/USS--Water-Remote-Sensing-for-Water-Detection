"""Inference: single tiles, 1000 px patch compression, and large-scene tiling with blending.

Follows the paper (Section 2.2 and 2.5):

* ``predict_patches``: split an image into 1000x1000 patches, resize each to 512x512 for the model,
  resize the prediction back ("patch compression").
* ``predict_large_scene``: split very large scenes into 2000x2000 blocks with a 64 px overlap,
  run ``predict_patches`` on each block, and alpha-blend the overlaps into one seamless mask.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from .data import to_tensor
from .models import build_model


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- checkpoints

def save_checkpoint(path: str | Path, model: torch.nn.Module, config: dict, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config, **(extra or {})}, path)


def load_checkpoint(path: str | Path, device: str | torch.device | None = None):
    """Load a checkpoint saved by ``usswater train``. Returns (model, config)."""
    device = pick_device(str(device) if device else None)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


# Trained weights published by the authors: the 13 models of the December 2026 CPU study, one file per run,
# on the repository's Releases page. Scores, logs and settings of each run are in results/cpu_study/<name>/.
# U-Net+ and MSResNet-34 have not been trained yet.
RELEASE_URL = ("https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/releases/download/"
               "cpu-study-2026-12")
PRETRAINED: dict[str, tuple[str, str]] = {  # name -> (start of the file's SHA-256, what it is)
    "new_unet_effb0_better": ("e3cc0186b8b9", "new approach (U-Net + EfficientNet-B0), random split: test IoU 93.6% (recommended)"),
    "new_unet_effb0_better_site_holdout": ("617f7c06fb35", "new approach, trained without the held-out sites: test IoU 90.5% on new sites"),
    "paper_segformer_b0": ("dd72a626024b", "SegFormer-B0, paper protocol (reduced), random split: test IoU 92.2%"),
    "paper_segformer_b0_site_holdout": ("418adafa1320", "SegFormer-B0, paper protocol (reduced), held-out sites: test IoU 90.4%"),
    "paper_deeplabv3plus": ("e3bc98f20693", "DeepLabV3+ (ResNet-50), paper protocol (reduced), random split: test IoU 92.0%"),
    "paper_pspnet": ("c5ac90ecd642", "PSPNet (ResNet-50), paper protocol (reduced), random split: test IoU 90.6%"),
    "pilot_segformer_b0": ("2aa302e80715", "SegFormer-B0 after 2 epochs (pilot run): test IoU 89.8%"),
    "select_segformer_b0_paper": ("9b8838b776f9", "selection run: SegFormer-B0, paper recipe, 25 epochs (validation IoU 93.9%)"),
    "select_segformer_b0_better": ("1531f067c3d9", "selection run: SegFormer-B0, better recipe, 25 epochs (validation IoU 94.3%)"),
    "select_segformer_b0_better_native": ("4bc1bc6d16db", "selection run: SegFormer-B0, better recipe at full 0.3 m resolution (validation IoU 91.8%)"),
    "select_unet_resnet34_better": ("89cd10fb1232", "selection run: U-Net + ResNet-34, better recipe (validation IoU 94.3%)"),
    "select_unet_effb0_better": ("e9a40cf43cf7", "selection run: U-Net + EfficientNet-B0, better recipe (validation IoU 95.6%)"),
    "select_segformer_b2_better": ("cff103bb40f0", "selection run: SegFormer-B2, better recipe (validation IoU 94.8%)"),
}
PRETRAINED_URLS: dict[str, str] = {name: f"{RELEASE_URL}/{name}.pt" for name in PRETRAINED}
DEFAULT_PRETRAINED = "new_unet_effb0_better"


def load_pretrained(name: str = DEFAULT_PRETRAINED, device: str | None = None, cache_dir: str | Path | None = None):
    """Download (once) and load published trained weights; ``name`` is a key of ``PRETRAINED``.
    Returns (model, config); ``config["split"]`` is the split the model was trained on."""
    if name not in PRETRAINED_URLS:
        raise FileNotFoundError(
            f"No published weights named {name!r}. Choose one of {list(PRETRAINED)}, or load your own "
            "checkpoint with load_checkpoint('runs/<model>/last.pt')."
        )
    cache = Path(cache_dir or Path(torch.hub.get_dir()) / "usswater")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.pt"
    if not path.exists():
        torch.hub.download_url_to_file(PRETRAINED_URLS[name], str(path), hash_prefix=PRETRAINED[name][0])
    return load_checkpoint(path, device)


def load_model(weights: str | Path = DEFAULT_PRETRAINED, device: str | None = None):
    """Published weights by name (a key of ``PRETRAINED``) or your own checkpoint file. Returns (model, config)."""
    return load_pretrained(str(weights), device) if str(weights) in PRETRAINED else load_checkpoint(weights, device)

# ---------------------------------------------------------------- prediction

@torch.no_grad()
def forward_padded(model: torch.nn.Module, x: torch.Tensor, multiple: int = 32) -> torch.Tensor:
    """Model output for any input size. Most encoders need height and width divisible by 32, so the input
    is reflect-padded up to that and the output cropped back (e.g. a full 1000 x 1000 tile runs at 1024)."""
    h, w = x.shape[-2:]
    ph, pw = -h % multiple, -w % multiple
    if not (ph or pw):
        return model(x)
    return model(F.pad(x, (0, pw, 0, ph), mode="reflect"))[..., :h, :w]


def predict_tile(
    model: torch.nn.Module,
    image: np.ndarray,
    input_size: int = 512,
    normalize: str = "imagenet",
    device: torch.device | None = None,
    tta: bool = False,
) -> np.ndarray:
    """Water probability (HxW float32) for one RGB uint8 image of any size.

    ``tta``: average the predictions for the image and its horizontal, vertical and double flips.
    """
    device = device or next(model.parameters()).device
    h, w = image.shape[:2]
    x = to_tensor(image, normalize)[None].to(device)
    x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False, antialias=True)
    flips = [(), (3,), (2,), (2, 3)] if tta else [()]
    prob = 0
    for dims in flips:
        out = forward_padded(model, x.flip(dims) if dims else x)
        prob = prob + torch.sigmoid(out.float().flip(dims) if dims else out.float())
    prob = F.interpolate(prob / len(flips), size=(h, w), mode="bilinear", align_corners=False)
    return prob[0, 0].cpu().numpy()


def _starts(n: int, patch: int) -> list[int]:
    """Window starts covering [0, n). The last window is shifted inward so it stays full-size
    (a thin leftover strip would otherwise be stretched badly when resized to the model input)."""
    if n <= patch:
        return [0]
    return list(range(0, n - patch, patch)) + [n - patch]


def predict_patches(model, image: np.ndarray, patch: int = 1000, **kw) -> np.ndarray:
    """Patch compression: ``patch``-sized pieces, each resized to the model input and back."""
    h, w = image.shape[:2]
    acc = np.zeros((h, w), dtype=np.float32)
    cnt = np.zeros((h, w), dtype=np.float32)
    for y in _starts(h, patch):
        for x in _starts(w, patch):
            acc[y : y + patch, x : x + patch] += predict_tile(model, image[y : y + patch, x : x + patch], **kw)
            cnt[y : y + patch, x : x + patch] += 1
    return acc / cnt


def _ramp_weights(h: int, w: int, overlap: int, top: bool, bottom: bool, left: bool, right: bool) -> np.ndarray:
    """Linear 0->1 ramps on the sides that overlap a neighbouring block (alpha blending)."""
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    if overlap > 0:
        r = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        if top:
            wy[:overlap] = np.minimum(wy[:overlap], r)
        if bottom:
            wy[-overlap:] = np.minimum(wy[-overlap:], r[::-1])
        if left:
            wx[:overlap] = np.minimum(wx[:overlap], r)
        if right:
            wx[-overlap:] = np.minimum(wx[-overlap:], r[::-1])
    return wy[:, None] * wx[None, :]


def predict_large_scene(
    model,
    image: np.ndarray,
    block: int = 2000,
    overlap: int = 64,
    patch: int = 1000,
    progress: bool = True,
    **kw,
) -> np.ndarray:
    """Water probability for an arbitrarily large scene (blocks + overlap + alpha blending).

    Blocks overlap by at least ``overlap`` pixels; the last block in each direction is shifted
    inward so every block is full-size (so no block is stretched when resized for the model).
    """
    h, w = image.shape[:2]
    if h <= block and w <= block:
        return predict_patches(model, image, patch=patch, **kw)

    def starts(n: int) -> list[int]:
        if n <= block:
            return [0]
        return list(range(0, n - block, block - overlap)) + [n - block]

    ys, xs = starts(h), starts(w)
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    for y in tqdm(ys, desc="block rows", disable=not progress):
        for x in xs:
            y1, x1 = min(y + block, h), min(x + block, w)
            prob = predict_patches(model, image[y:y1, x:x1], patch=patch, **kw)
            wgt = _ramp_weights(y1 - y, x1 - x, overlap, top=y > 0, bottom=y1 < h, left=x > 0, right=x1 < w)
            acc[y:y1, x:x1] += prob * wgt
            wsum[y:y1, x:x1] += wgt
    return acc / np.maximum(wsum, 1e-6)


def to_mask(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Post-processing from the paper: water where probability > 0.5 -> uint8 {0, 1}."""
    return (prob > threshold).astype(np.uint8)


def save_mask(mask: np.ndarray, path: str | Path, reference: str | Path | None = None) -> None:
    """Save a {0,1} mask as PNG (0/255), or as GeoTIFF with the reference raster's georeferencing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".tif", ".tiff") and reference is not None:
        try:
            import rasterio
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Writing GeoTIFF needs rasterio: pip install rasterio") from e
        with rasterio.open(reference) as src:
            profile = src.profile | {"count": 1, "dtype": "uint8", "compress": "deflate", "nodata": None}
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(mask.astype(np.uint8), 1)
        return
    Image.fromarray((mask * 255).astype(np.uint8)).save(path)
