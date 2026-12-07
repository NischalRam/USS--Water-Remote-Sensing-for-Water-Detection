# USS-Water: High-Resolution Surface-Water Detection in the United States

[![Paper](https://img.shields.io/badge/Paper-Hydrological%20Sciences%20Journal-1f6feb)](https://doi.org/10.1080/02626667.2026.2729470)
[![DOI](https://img.shields.io/badge/DOI-10.1080%2F02626667.2026.2729470-blue)](https://doi.org/10.1080/02626667.2026.2729470)
[![Open the start notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/blob/main/notebooks/00_start_here.ipynb)
[![Open the start notebook in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nischalvooda/uss-water-surface-water-detection-step-by-step)
[![Code and weights: MIT](https://img.shields.io/badge/code%20%26%20weights-MIT-green)](LICENSE)
[![Masks and metadata: CC BY 4.0](https://img.shields.io/badge/masks%20%26%20metadata-CC%20BY%204.0-lightgrey)](LICENSE-DATA.md)

Dataset, code, notebooks and trained models for the paper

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
  <br>
  <img src="assets/examples/Creek_1058_mask.png" width="13%" alt="creek mask">
  <img src="assets/examples/Harbor_460_mask.png" width="13%" alt="harbor mask">
  <img src="assets/examples/Lagoon_781_mask.png" width="13%" alt="lagoon mask">
  <img src="assets/examples/Lake_526_mask.png" width="13%" alt="lake mask">
  <img src="assets/examples/Ocean_916_mask.png" width="13%" alt="ocean / coastal mask">
  <img src="assets/examples/Pond_1315_mask.png" width="13%" alt="pond mask">
  <img src="assets/examples/River_236_mask.png" width="13%" alt="river mask">
  <br><sub>Creek · Harbor · Lagoon · Lake · Ocean/coastal · Pond · River. Top: image (imagery © Google). Bottom: its mask, water in white.</sub>
</p>

## Highlights

* **1,481 RGB tiles**, 1000 × 1000 pixels at **0.3 m** per pixel, from Google Earth, about **1.48 billion labelled pixels**.
* Sites across the United States, including Alaska and Hawaii, in **seven scene categories**: creeks, harbors/shipyards,
  lagoons, lakes, ocean/coastal waters, ponds and rivers.
* The task is **binary segmentation**: every pixel is water or non-water. Categories describe the scene; the model does
  not predict them.
* **U-Net+** reaches an IoU of 83.2% and an F1-score of 93.6% at **6 frames per second using 4.2 GB** of GPU memory,
  the best accuracy-per-memory of the tested models.
* A **re-training study (December 2026)** adds a test on whole sites kept out of training: about **90% IoU on places
  never seen in training** (see [Results](#re-training-study-december-2026)).
* **Ready to use:** a Python package, 7 notebooks and **13 trained models** with their full training logs. Start with
  the step-by-step notebook [`00_start_here`](notebooks/00_start_here.ipynb), which runs in [Google Colab](https://colab.research.google.com/github/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/blob/main/notebooks/00_start_here.ipynb)
  without a GPU.

## Get started

**In your browser, nothing to install:** open [`notebooks/00_start_here.ipynb` in Google Colab](https://colab.research.google.com/github/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/blob/main/notebooks/00_start_here.ipynb) and choose
*Runtime → Run all*. Step by step, it downloads the code and the dataset, shows a tile and its mask, loads a trained
model, finds water in test tiles, scores the model on the whole test set, and runs it on your own image. It needs no
GPU and takes about 10 minutes. The same notebook is [published on Kaggle](https://www.kaggle.com/code/nischalvooda/uss-water-surface-water-detection-step-by-step) with all its results: read it
there, or click *Copy & Edit* to run it yourself (turn on *Internet* in the notebook settings).

**On your own computer:**

```bash
git clone https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection.git   # about 1 GB with the dataset
cd USS--Water-Remote-Sensing-for-Water-Detection
pip install -e ".[notebooks]"   # the usswater package (PyTorch) and the notebook tools
jupyter lab notebooks/00_start_here.ipynb
```

**In Python** (from the repository folder):

```python
from usswater.data import read_image
from usswater.predict import load_pretrained, predict_large_scene, save_mask, to_mask

model, cfg = load_pretrained("new_unet_effb0_better")   # downloads the trained weights once (25 MB)
image = read_image("images/32.71531270533435,-117.23088425559169_California_Harbor_460.jpg")   # or any RGB image
water = to_mask(predict_large_scene(model, image, input_size=cfg["input_size"], normalize=cfg["normalize"]))
save_mask(water, "harbor_water.png")   # white = water
```

**From the command line** (from the repository folder, where `images/` and `masks/` are):

```bash
usswater weights                                                        # list the 13 trained models
usswater evaluate --checkpoint new_unet_effb0_better --data-root .      # score a model on its test tiles
usswater predict --checkpoint new_unet_effb0_better --input my_scene.tif --output my_scene_water.tif
usswater train --model unetplus --data-root . --out-dir runs/unetplus   # train with the paper's settings (GPU)
```

`usswater <command> --help` lists every option. A `.tif` output keeps the georeferencing of a GeoTIFF input
(`pip install rasterio`).

## Dataset

| category | images | share | sites | water share of pixels |
|---|---:|---:|---:|---:|
| Creeks | 239 | 16.1% | 33 | 41.6% |
| Harbors / shipyards | 230 | 15.5% | 30 | 51.2% |
| Lagoons | 133 | 9.0% | 23 | 35.0% |
| Lakes | 256 | 17.3% | 9 | 53.9% |
| Ocean / coastal waters | 152 | 10.3% | 3 | 50.2% |
| Ponds | 255 | 17.2% | 43 | 41.2% |
| Rivers | 216 | 14.6% | 5 | 46.3% |
| **Total** | **1,481** | **100%** | **146** | **46.1%** |

### Repository layout

```
images/                 1,481 RGB image tiles (.jpg)
masks/                  1,481 binary masks, one per image (<image name>_mask.jpg)
filename_fixes.csv      file names corrected in December 2026 (see below)
removed_tiles.csv       tiles removed in December 2026 (see below)
src/usswater/           Python package: data loading, models, training, evaluation, prediction
                        (resources/: metadata table, official states, train/test splits)
notebooks/              notebooks (see "Notebooks"); 2024_tensorflow/ holds the original 2024 notebooks
results/cpu_study/      settings, per-epoch logs and scores of every trained model
reports/                study report, model card, dataset changes, list of data issues
tools/, tests/          scripts used for the study and the release; unit tests
assets/                 pictures used in this README
```

### File names

```
images/<latitude>,<longitude>_<State>_<Category>_<ID>.jpg
masks/<latitude>,<longitude>_<State>_<Category>_<ID>_mask.jpg
```

* `latitude, longitude`: location of the site (WGS 84). Several neighbouring tiles share one site.
* `Category`: `Creek`, `Harbor`, `Lagoon`, `Lake`, `Ocean`, `Pond` or `River`.
* Mask pixels are **1 = water, 0 = non-water**, so masks look black in an image viewer (multiply by 255 to see them).

**Metadata and splits** (in [`src/usswater/resources/`](src/usswater/resources)): `uss_water_metadata.csv` has one row
per tile (coordinates, official state and county, category, site, share of water); `split_random_image_v1.csv` is
the paper's random 90/10 split and `split_site_holdout_v1.csv` keeps whole sites out of training, to test on new
places.

**Corrections (December 2026):** 99 file names were corrected (74 tiles had the wrong state, 25 had a hidden space
before `Washington`), and 2 tiles whose masks missed visible water were removed, so the dataset has 1,481 tiles instead
of the paper's 1,483. The remaining images and masks are unchanged; [`filename_fixes.csv`](filename_fixes.csv) and
[`removed_tiles.csv`](removed_tiles.csv) list every change.

### Load one tile without the package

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

### In the paper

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

### Re-training study (December 2026)

The original training code, weights and test split were not kept, so we reimplemented the training from the paper's
description and trained the models again on a CPU (a 4-core Intel Xeon; no GPU was available). To fit in CPU time,
each training step sees a random 256 × 256 crop of the 512 × 512 resized tile instead of the whole tile. Everything
else follows the paper: Adam (1 × 10⁻⁴), binary cross-entropy + Dice loss, 60 epochs, batch size 8, the same
augmentation, and testing on whole tiles. **These scores are therefore not one-to-one comparable with the paper's
table above.** MSResNet-34 and U-Net+ have not been trained again yet.

We also tried a **new approach**: a U-Net with an ImageNet-pretrained EfficientNet-B0 encoder, trained for 25 epochs
with AdamW (learning rate 3 × 10⁻⁴, weight decay 1 × 10⁻⁴), a cosine learning-rate schedule and stronger augmentation
(90° turns, colour jitter). The recipe and the encoder were chosen on validation tiles taken from the training set;
the test tiles were used only once, at the end.

The models are tested on two splits:

* **Random split** (`random_image_v1`): the paper's protocol, 90/10 at tile level, 149 test tiles. Neighbouring tiles
  of one site can fall on both sides, so this measures performance on places like those seen in training.
* **Held-out sites** (`site_holdout_v1`): 26 whole sites (165 tiles) are kept out of training, so this measures
  performance on new places.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results/iou_by_model_dark.png">
  <img src="assets/results/iou_by_model_light.png" width="760" alt="Water IoU by model. Random split: new approach 93.6%, SegFormer-B0 92.2%, DeepLabV3+ 92.0%, PSPNet 90.6%. Held-out sites: new approach 90.5%, SegFormer-B0 90.4%.">
</picture>
</p>

**Random split** (149 test tiles):

| model | parameters | IoU (%) | F1 (%) | precision (%) | recall (%) | IoU with flips (%) | CPU training time | CPU speed (tiles/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **New approach** (U-Net + EfficientNet-B0) | 6.3 M | **93.6** | **96.7** | **95.5** | 97.9 | **93.9** | **4.7 h** | 2.8 |
| SegFormer-B0 | 3.7 M | 92.2 | 95.9 | 94.3 | 97.7 | 92.4 | 5.6 h | 2.7 |
| DeepLabV3+ (ResNet-50) | 26.7 M | 92.0 | 95.8 | 93.8 | 97.9 | 92.5 | 14.5 h | 1.3 |
| PSPNet (ResNet-50) | 24.3 M | 90.6 | 95.0 | 92.5 | 97.7 | 90.8 | 6.0 h | **3.7** |

**Held-out sites** (165 test tiles from 26 sites):

| model | IoU (%) | F1 (%) | precision (%) | recall (%) |
|---|---:|---:|---:|---:|
| **New approach** (U-Net + EfficientNet-B0) | 90.5 | 95.0 | 94.8 | 95.2 |
| SegFormer-B0 | 90.4 | 95.0 | 97.8 | 92.3 |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results/iou_by_category_dark.png">
  <img src="assets/results/iou_by_category_light.png" width="760" alt="Water IoU of the new approach by scene category on held-out sites: pond 97.4%, lake 96.1%, creek 95.6%, lagoon 94.6%, harbor/shipyard 90.7%, river 86.7%, ocean/coastal 78.0%.">
</picture>
</p>

**IoU (%) by category on held-out sites:**

| category | test tiles | New approach | SegFormer-B0 |
|---|---:|---:|---:|
| Pond | 26 | 97.4 | 97.7 |
| Lake | 26 | 96.1 | 96.7 |
| Creek | 24 | 95.6 | 95.9 |
| Lagoon | 13 | 94.6 | 95.7 |
| Harbor / shipyard | 23 | 90.7 | 90.0 |
| River | 28 | 86.7 | 86.4 |
| Ocean / coastal | 25 | 78.0 | 76.8 |

**What the numbers show**

* On the random split the new approach scores highest, with a quarter of the parameters of DeepLabV3+ and PSPNet
  and the shortest training time. Resampling
  the test sites (bootstrap, 95% interval), its 1.4-point lead over SegFormer-B0 is not significant (−0.7 to +3.7
  points) and its 1.6-point lead over DeepLabV3+ is borderline (0.0 to +3.0).
* On sites never seen in training, the new approach and SegFormer-B0 tie (90.5% and 90.4% IoU; interval −0.5 to +0.6
  points). SegFormer-B0 misses more water (recall 92.3%) and the new approach marks more non-water as water
  (precision 94.8%).
* New places cost 2 to 3 points of IoU compared with the random split (1.8 for SegFormer-B0, 3.1 for the new
  approach).
* Ponds, lakes, creeks and lagoons are easy (about 95–98% IoU on new sites). Rivers (about 87%) and especially ocean and
  coastal scenes (77–78%), with surf, foam and wet sand, are the hardest.
* Flipping the test tiles and averaging the predictions adds 0.2 to 0.5 points of IoU.

**Why the IoU values are higher than in the paper.** Here IoU and F1 are computed from the pixels of all test tiles
pooled together, so IoU = F1 / (2 − F1). The paper's IoU values are lower than this relation gives for its F1 values
(an F1 of 94.1% corresponds to an IoU of 88.9%), so they were computed differently. Compare F1 with the paper rather
than IoU: 95.0–96.7% here against 92.0–95.4% in the paper.

CPU training times and speeds were measured on this one CPU and say nothing about GPU speed.

More detail: the [study report](reports/final_documents/study_report.md), the
[model card](reports/final_documents/model_card.md) of the new approach, and every training curve in notebook
[`07_training_logs`](notebooks/07_training_logs.ipynb).

## Trained models

The weights of all 13 models of the re-training study are on the
[Releases page](https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/releases/tag/cpu-study-2026-12). They load by name, and download once:
`load_pretrained("<name>")` in Python, `--checkpoint <name>` on the command line, or `WEIGHTS = "<name>"` in the
notebooks. The settings, per-epoch log and scores of each are in [`results/cpu_study/<name>/`](results/cpu_study),
and notebook [`07_training_logs`](notebooks/07_training_logs.ipynb) plots them all.

| name | model | what it is | trained on | score | size |
|---|---|---|---|---:|---:|
| `new_unet_effb0_better` | U-Net + EfficientNet-B0 | **new approach** (recommended) | random split, all training tiles | test IoU 93.6% | 25 MB |
| `new_unet_effb0_better_site_holdout` | U-Net + EfficientNet-B0 | new approach | all training tiles except 26 held-out sites | test IoU 90.5% (new sites) | 25 MB |
| `paper_segformer_b0` | SegFormer-B0 | paper settings | random split, all training tiles | test IoU 92.2% | 15 MB |
| `paper_segformer_b0_site_holdout` | SegFormer-B0 | paper settings | all training tiles except 26 held-out sites | test IoU 90.4% (new sites) | 15 MB |
| `paper_deeplabv3plus` | DeepLabV3+ (ResNet-50) | paper settings | random split, all training tiles | test IoU 92.0% | 107 MB |
| `paper_pspnet` | PSPNet (ResNet-50) | paper settings | random split, all training tiles | test IoU 90.6% | 98 MB |
| `pilot_segformer_b0` | SegFormer-B0 | 2-epoch pilot | random split, all training tiles | test IoU 89.8% | 15 MB |
| `select_segformer_b0_paper` | SegFormer-B0 | selection: paper recipe | random split, 90% of training tiles | validation IoU 93.9% | 15 MB |
| `select_segformer_b0_better` | SegFormer-B0 | selection: better recipe | random split, 90% of training tiles | validation IoU 94.3% | 15 MB |
| `select_segformer_b0_better_native` | SegFormer-B0 | selection: better recipe, full 0.3 m resolution | random split, 90% of training tiles | validation IoU 91.8% | 15 MB |
| `select_unet_resnet34_better` | U-Net + ResNet-34 | selection: encoder | random split, 90% of training tiles | validation IoU 94.3% | 98 MB |
| `select_unet_effb0_better` | U-Net + EfficientNet-B0 | selection: encoder | random split, 90% of training tiles | validation IoU 95.6% | 25 MB |
| `select_segformer_b2_better` | SegFormer-B2 | selection: encoder | random split, 90% of training tiles | validation IoU 94.8% | 99 MB |

Test scores are on 149 random-split test tiles, or on the held-out sites; selection runs were scored on validation
tiles taken from the training set, never on the test tiles. U-Net+ and MSResNet-34 have not been trained again yet:
they need a GPU (notebooks 03 and 04).

**Models in the package** (`usswater.models.build_model(name)`; all output one water logit per pixel):

| name | model | parameters |
|---|---|---:|
| `unetplus` | U-Net+ (reimplemented from the paper's description) | 17.5 M |
| `unet` | plain U-Net (speed reference) | 31.0 M |
| `deeplabv3plus` | DeepLabV3+, ResNet-50 encoder (ImageNet) | 26.7 M |
| `pspnet` | PSPNet, ResNet-50 encoder (ImageNet) | 24.3 M |
| `segformer_b0`, `segformer_b2` | SegFormer, MiT-B0 / MiT-B2 encoder (ImageNet) | 3.7 M / 24.7 M |
| `msresnet34` | MSResNet-34-style network (an approximation: the original code is not public) | 27.2 M |
| `unet_effb0`, `unet_resnet34` | U-Net with an EfficientNet-B0 / ResNet-34 encoder (ImageNet) | 6.3 M / 24.4 M |

## Notebooks

Each notebook installs what it needs and finds or downloads the dataset by itself, in Google Colab, Kaggle or Jupyter
on your own computer.

| notebook | what it does | runs on |
|---|---|---|
| [`00_start_here`](notebooks/00_start_here.ipynb) | **step by step:** get the data, load a trained model, find water, score the model, use your own image | CPU, about 10 min |
| [`01_explore_dataset`](notebooks/01_explore_dataset.ipynb) | metadata, map of the sites, categories, share of water, train/test splits | CPU |
| [`03_train_unetplus`](notebooks/03_train_unetplus.ipynb) | train U-Net+ with the paper's settings and compare with the paper | GPU recommended |
| [`04_benchmark_models`](notebooks/04_benchmark_models.ipynb) | train and compare all models of the paper's benchmark | GPU recommended |
| [`05_large_scene_inference`](notebooks/05_large_scene_inference.ipynb) | water maps for scenes too big for memory, GeoTIFF in and out | CPU |
| [`06_review_data_issues`](notebooks/06_review_data_issues.ipynb) | every renamed, removed or flagged tile, next to its mask | CPU |
| [`07_training_logs`](notebooks/07_training_logs.ipynb) | loss and validation curves, training time and scores of all 13 trained models; saved with its outputs, so it reads on GitHub | nothing to install |

The original 2024 notebooks (TensorFlow, Kaggle) are in [`notebooks/2024_tensorflow/`](notebooks/2024_tensorflow); they
download their models from Google Drive.

## Development

```bash
pip install -e ".[dev,notebooks]"
python -m pytest                    # unit tests (no dataset needed)
python tools/build_notebooks.py     # the notebooks are generated from this script: edit cells there
```

`tools/run_study.py` is the script that trained the 13 models (its plan is in
[`reports/cpu_study_plan.md`](reports/cpu_study_plan.md)), `tools/readme_figures.py` draws the charts of this README,
and `tools/export_release.py` copies the code and results into this repository.

## Licence and terms of use

* **Code and trained weights:** MIT licence ([`LICENSE`](LICENSE)).
* **Masks, metadata and annotations:** CC BY 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)): free to share and adapt,
  with credit; please cite the paper.
* **Images:** Google Earth imagery (© Google and its imagery providers). They remain subject to the Google Earth /
  Google Maps terms, attribution requirements and the rights of the imagery providers; the authors do **not** relicense
  them. If you reuse or redistribute the images, it is up to you to make sure that complies with those terms.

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
