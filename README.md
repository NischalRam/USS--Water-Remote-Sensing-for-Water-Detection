# USS-Water: High-Resolution Surface-Water Detection in the United States

[![Paper](https://img.shields.io/badge/Paper-Hydrological%20Sciences%20Journal-1f6feb)](https://doi.org/10.1080/02626667.2026.2729470)
[![DOI](https://img.shields.io/badge/DOI-10.1080%2F02626667.2026.2729470-blue)](https://doi.org/10.1080/02626667.2026.2729470)

Dataset and notebooks for the paper

> **A novel high-resolution satellite imagery approach for surface water detection in the United States**<br>
> Nischal Vooda, Mohammed Sohaib Uddin, Madhu Goutham Reddy Ambati, Abdul Rahman Shaikh, Mani Sai Lakshmi Karasani,
> M. Courtney Hughes and Mahdi Vaezi<br>
> *Hydrological Sciences Journal*, 2026 · **[https://doi.org/10.1080/02626667.2026.2729470](https://doi.org/10.1080/02626667.2026.2729470)**

**USS-Water** (United States Surface-Water) is a dataset of high-resolution RGB satellite image tiles with hand-made
water / non-water masks, built for mapping surface water across the United States. The paper also introduces
**U-Net+**, a lightweight U-Net variant that segments water quickly with little GPU memory.

<p align="center">
  <img src="images/39.01091332046095,-76.43454278556584_Maryland_Creek_1058.jpg" width="13%" alt="creek">
  <img src="images/32.71531270533435,-117.23088425559169_California_Harbor_460.jpg" width="13%" alt="harbor">
  <img src="images/47.873527928238246,-114.03136256361226_Montana_Lagoon_781.jpg" width="13%" alt="lagoon">
  <img src="images/42.9208987628,-122.1500879551_Oregon_Lake_526.jpg" width="13%" alt="lake">
  <img src="images/43.5617272541,-124.2125971787_Oregon_Ocean_916.jpg" width="13%" alt="ocean / coastal">
  <img src="images/36.789378605262165,-77.73412766401994_Virginia_Pond_1315.jpg" width="13%" alt="pond">
  <img src="images/34.2955186452,-114.1249388107_Arizona_River_236.jpg" width="13%" alt="river">
  <br><sub>Creek · Harbor · Lagoon · Lake · Ocean/coastal · Pond · River (imagery © Google)</sub>
</p>

## Highlights

* **1,481 RGB tiles**, 1000 × 1000 pixels at **0.3 m** per pixel, from Google Earth, about **1.48 billion labelled pixels**.
* Sites across the United States, including Alaska and Hawaii, in **seven scene categories**: creeks, harbors/shipyards,
  lagoons, lakes, ocean/coastal waters, ponds and rivers.
* The task is **binary segmentation**: every pixel is water or non-water. Categories describe the scene; the model does
  not predict them.
* **U-Net+** reaches an IoU of 83.2% and an F1-score of 93.6% at **6 frames per second using 4.2 GB** of GPU memory,
  the best accuracy-per-memory of the tested models.

## Dataset

| category | images | share |
|---|---:|---:|
| Creeks | 239 | 16.1% |
| Harbors / shipyards | 230 | 15.5% |
| Lagoons | 133 | 9.0% |
| Lakes | 256 | 17.3% |
| Ocean / coastal waters | 152 | 10.3% |
| Ponds | 255 | 17.2% |
| Rivers | 216 | 14.6% |
| **Total** | **1,481** | **100%** |

### Repository layout

```
images/                 1,481 RGB image tiles (.jpg)
masks/                  1,481 binary masks, one per image (<image name>_mask.jpg)
filename_fixes.csv      file names corrected in December 2026 (see below)
removed_tiles.csv       tiles removed in December 2026 (see below)
*.ipynb                 notebooks (see "Notebooks")
```

### File names

```
images/<latitude>,<longitude>_<State>_<Category>_<ID>.jpg
masks/<latitude>,<longitude>_<State>_<Category>_<ID>_mask.jpg
```

* `latitude, longitude`: location of the site (WGS 84). Several neighbouring tiles share one site.
* `Category`: `Creek`, `Harbor`, `Lagoon`, `Lake`, `Ocean`, `Pond` or `River`.
* Mask pixels are **1 = water, 0 = non-water**, so masks look black in an image viewer (multiply by 255 to see them).

**Corrections (December 2026):** 99 file names were corrected (74 tiles had the wrong state, 25 had a hidden space
before `Washington`), and 2 tiles whose masks missed visible water were removed, so the dataset has 1,481 tiles instead
of the paper's 1,483. The remaining images and masks are unchanged; [`filename_fixes.csv`](filename_fixes.csv) and
[`removed_tiles.csv`](removed_tiles.csv) list every change.

## Quick start

```bash
git clone https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection.git   # about 1 GB
cd USS--Water-Remote-Sensing-for-Water-Detection
```

Load one tile and its mask in Python:

```python
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

name = "32.71531270533435,-117.23088425559169_California_Harbor_460"
image = np.array(Image.open(f"images/{name}.jpg"))
water = np.array(Image.open(f"masks/{name}_mask.jpg").convert("L")) > 0   # True = water

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(image); ax[0].set_title("image")
ax[1].imshow(water, cmap="gray"); ax[1].set_title(f"mask: {water.mean():.0%} water")
plt.show()
```

## Method: U-Net+

U-Net+ keeps the U-Net encoder–decoder with skip connections and adds four changes for speed and memory:

1. **Patch compression:** each 1000 × 1000 tile is resized to 512 × 512 for the network and the prediction is resized
   back, so the core layers process about 75% fewer pixels.
2. **Depth-wise separable convolutions with group normalization:** about 40% fewer parameters than a standard U-Net.
3. **Swish activation** instead of ReLU, for smoother gradients.
4. **Lightweight attention** on the skip connections, for better fusion of encoder and decoder features.

**Training setup:** random 90/10 split at tile level; Adam (learning rate 1 × 10⁻⁴); combined binary cross-entropy and
Dice loss; 60 epochs, batch size 8; random flips, 0–15° rotations and ±10% brightness; water where the predicted
probability is above 0.5. PyTorch 2.2 on an NVIDIA RTX 3090 (24 GB).

**Large scenes:** images too big for GPU memory are split into 2000 × 2000-pixel blocks with a 64-pixel overlap,
predicted block by block, and blended across the overlaps into one seamless water mask (about 12% extra compute).

## Results

Benchmark on the USS-Water test set (random 90/10 tile-level split), as reported in the paper:

| model | IoU (%) | precision | recall | F1 (%) | FPS | GPU memory (GB) |
|---|---:|---:|---:|---:|---:|---:|
| DeepLabV3+ (ResNet-50) | 81.6 | 0.90 | 0.95 | 92.0 | 3.2 | 8.4 |
| MSResNet-34 | **84.1** | 0.96 | 0.94 | **95.4** | 1.9 | 10.7 |
| PSPNet (ResNet-50) | 82.3 | 0.94 | 0.92 | 93.0 | 2.8 | 9.1 |
| SegFormer-B0 | 83.4 | 0.95 | 0.93 | 94.1 | 4.5 | 5.8 |
| **U-Net+ (ours)** | 83.2 | **0.98** | 0.88 | 93.6 | **6.0** | **4.2** |

MSResNet-34 is the most accurate; U-Net+ is the fastest and lightest, with the highest IoU per GB of GPU memory.

**Case studies** on large scenes that were not part of the dataset:

| scene | size (pixels) | IoU (%) | F1 (%) |
|---|---|---:|---:|
| Jackson Park, Chicago, Illinois | 8,368 × 7,977 | 82.1 | 92.7 |
| Gary Community School Corporation area, Gary, Indiana | 21,904 × 12,236 | 80.9 | 92.1 |

**Limitations** (see the paper for details): the split is random at tile level, so the scores measure performance on
places like those in training, not on unseen regions; RGB-only input makes shadows, turbid water, aquatic vegetation
and dark urban surfaces harder; the model was trained on top-down (nadir) imagery only.

## Notebooks

The notebooks in this repository are written for Kaggle with TensorFlow 2.15. They download trained models and sample
images from Google Drive with `gdown`.

| notebook | what it does |
|---|---|
| `uss-water-remote-sensing-for-water-detection.ipynb` | loads a trained U-Net (512 × 512 input) and predicts water masks for tiles and for large images split into 1000 × 1000 patches |
| `deeplabv3-water-final.ipynb` | the same workflow with a DeepLabV3 model |
| `start code visualize dataset image and mask mapping.ipynb` | shows each image next to its mask |

Coming soon: the PyTorch U-Net+ code, trained weights and benchmark notebooks.

## Imagery and terms of use

The images are **Google Earth imagery (© Google and its imagery providers)**. They remain subject to the Google Earth /
Google Maps terms, attribution requirements and the rights of the imagery providers; the authors do **not** relicense
them. If you reuse or redistribute the images, it is up to you to make sure that complies with those terms. The masks
and annotations were made by the authors; please cite the paper when you use them.

## Citation

If you use USS-Water or U-Net+, please cite:

```bibtex
@article{vooda2026usswater,
  title   = {A novel high-resolution satellite imagery approach for surface water detection in the United States},
  author  = {Vooda, Nischal and Uddin, Mohammed Sohaib and Ambati, Madhu Goutham Reddy and Shaikh, Abdul Rahman and
             Karasani, Mani Sai Lakshmi and Hughes, M. Courtney and Vaezi, Mahdi},
  journal = {Hydrological Sciences Journal},
  year    = {2026},
  doi     = {10.1080/02626667.2026.2729470},
  url     = {https://doi.org/10.1080/02626667.2026.2729470}
}
```

Vooda, N., Uddin, M.S., Ambati, M.G.R., Shaikh, A.R., Karasani, M.S.L., Hughes, M.C. and Vaezi, M., 2026. A novel
high-resolution satellite imagery approach for surface water detection in the United States. *Hydrological Sciences
Journal*. https://doi.org/10.1080/02626667.2026.2729470

## Authors and acknowledgements

Northern Illinois University, DeKalb, Illinois, USA. Corresponding author: Dr. Mahdi Vaezi, Department of Engineering
Technology ([ORCID 0000-0001-8649-1573](https://orcid.org/0000-0001-8649-1573)).

We thank Elizabeth J. Folkmann for her help with image labelling and GIS image production.
