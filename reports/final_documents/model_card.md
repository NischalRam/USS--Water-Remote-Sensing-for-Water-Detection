# Model card: U-Net + EfficientNet-B0 for USS-Water

A small water-segmentation model for top-down RGB imagery at about 0.6 m per pixel. It scores 90.5% IoU on sites it never saw and trains on a CPU in under 5 hours.

## Model

| Item | Value |
| --- | --- |
| Architecture | U-Net decoder with an EfficientNet-B0 encoder pretrained on ImageNet (segmentation\_models\_pytorch); one output channel, the water logit |
| Parameters | 6.3 million |
| Input | RGB tile resized to 512 × 512 (0.59 m per pixel for a 1000-pixel tile at 0.3 m), ImageNet normalization |
| Output | water probability per pixel, resized back to the tile; water where the probability is above 0.5 |
| Training | AdamW (learning rate 3 × 10⁻⁴, weight decay 10⁻⁴), cosine schedule, BCE + Dice loss, 25 epochs, batch 8, random 256 × 256 crops |
| Augmentation | flips, ±15° rotation, 90° turns, brightness, contrast, saturation and hue jitter |
| Compute | 4.7 hours of training on a 4-core Intel Xeon E5-1620 v2 CPU; about 2.8 tiles per second at inference on the same CPU |

Two checkpoints share this recipe, both on the repository's Releases page. `new_unet_effb0_better` was trained on the random split's 1,334 training tiles, saw all 146 sites and is the one to use. `new_unet_effb0_better_site_holdout` was trained without 26 held-out sites and measures accuracy on new places.

## Intended use

- Mapping surface water (lakes, ponds, rivers, creeks, harbors, lagoons, coast) in clear, top-down RGB imagery at about 0.3 to 0.6 m per pixel.
- Research on small-water mapping, and a baseline for USS-Water.

Not intended for flood-emergency decisions, oblique or night imagery, clouds or snow, or other sensors and resolutions without checking first.

## Performance

| Test set | Tiles | IoU | F1 | Precision | Recall |
| --- | --: | --: | --: | --: | --: |
| New sites (`site_holdout_v1`) | 165 | 90.5% | 95.0% | 94.8% | 95.2% |
| Random split (`random_image_v1`) | 149 | 93.6% | 96.7% | 95.5% | 97.9% |

The new-sites row is the accuracy to expect at a new location. Averaging 4 flipped predictions raises random-split IoU to 93.9%. Scores by scene category are in the study report.

## Known limitations

- **Murky, brown coastal water** is often missed: 78% IoU for ocean/coastal on new sites, and 12 to 21% at the Texas coast site.
- **Shallow, green, algae-covered rivers** look like vegetation and are missed.
- **Other imagery is untested.** The model saw only Google Earth mosaics of the United States, not NAIP, satellite or drone imagery.
- **No clear gain over the paper's recipe** on new places: it ties SegFormer-B0 there (90.5% vs 90.4% IoU).
- **Reduced training:** CPU, 256-pixel crops, one seed.

## How to use

```python
from usswater.predict import load_pretrained, predict_tile

model, cfg = load_pretrained("new_unet_effb0_better")  # downloads the weights once (25 MB)
prob = predict_tile(model, image, cfg["input_size"], cfg["normalize"], tta=True)  # image: H x W x 3 uint8 RGB
water = prob > 0.5
```

For scenes larger than a tile, `usswater.predict.predict_large_scene` predicts overlapping blocks and blends them into one mask.

## Data, license and citation

The images are Google Earth imagery (© Google and its imagery providers), which the authors do not relicense. The masks and metadata are released under CC BY 4.0, the code and the trained weights under the MIT license. Cite: Vooda, N. et al. (2026), *Hydrological Sciences Journal*, [doi:10.1080/02626667.2026.2729470](https://doi.org/10.1080/02626667.2026.2729470).
