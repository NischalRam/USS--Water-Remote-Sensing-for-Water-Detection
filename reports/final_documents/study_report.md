# USS-Water CPU study report (December 2026)

6 December 2026 · Nischal Vooda

## Summary

Rebuilt from the paper's text and trained on a CPU, the best model reaches **93.6% IoU** on the random test split and about **90.5% IoU on sites never seen in training**. The new approach ties the paper's SegFormer-B0 on those new sites.

- **The three paper models trained here score within 1.7 points of each other.** SegFormer-B0 reaches 92.2% IoU, DeepLabV3+ 92.0% and PSPNet 90.6%, with F1 1.8 to 3.8 points above the paper's. DeepLabV3+, last in the paper, ties SegFormer-B0 here.
- **The paper's IoU column does not match its F1.** Over pooled pixels, SegFormer-B0's reported F1 of 94.1% implies an IoU of about 88.9%, not the reported 83.4%. Our IoU and F1 come from the same pixel counts.
- **The new approach scores highest on the random split:** U-Net with an ImageNet EfficientNet-B0 encoder, AdamW with a cosine schedule, stronger augmentation and 25 epochs. It reaches 93.6% IoU and 96.7% F1 with 6.3 million parameters.
- **On new places it ties SegFormer-B0:** 90.5% vs 90.4% IoU on 165 tiles from 26 held-out sites. The 95% site-level interval of the difference is −0.5 to +0.6 points. Its random-split lead of 1.4 points is also within noise (−0.7 to +3.7).
- **Errors cluster at a few sites:** murky coastal water (78% IoU for ocean/coastal on new sites) and some rivers. Two tiles whose masks missed visible water were removed, so the dataset now has 1,481 tiles.

## What was run

Every model was trained on a CPU under a reduced version of the paper's protocol, then tested on whole tiles as in the paper. The machine has a 4-core Intel Xeon E5-1620 v2 (2013) and 30 GB of RAM. Its two AMD Radeon R7 370 cards are not supported by PyTorch.

| Setting | Paper | This study |
| --- | --- | --- |
| Code | original (not kept) | reimplemented from the paper's text (`usswater` package) |
| Optimizer and loss | Adam, learning rate 1 × 10⁻⁴; BCE + Dice | same |
| Epochs and batch size | 60 epochs, batch 8 | same |
| Augmentation | flips, ±15° rotation, ±10% brightness | same |
| Input | tile resized 1000 → 512 px (0.59 m per pixel) | same scale; each training step sees a random 256 × 256 crop of the resized tile |
| Testing | whole tiles, threshold 0.5 | same, plus a second test with test-time flips (4 flipped copies averaged) |
| Hardware | NVIDIA RTX 3090 (24 GB) | 4-core CPU, no GPU |

The crop keeps the pixel scale and the number of training steps but cuts compute by 4×. Scores are therefore close to, but not one-to-one with, a full-protocol run.

**Splits** (shipped with the package):

- `random_image_v1`: a stratified random 90/10 split by tile, as in the paper; the paper's own list was not kept. 149 test tiles.
- `site_holdout_v1`: whole sites held out, so the test set has only places never seen in training. 165 test tiles from 26 sites.

**Choosing the new approach without touching the test set:** 133 training tiles (10%) were set aside for validation. The recipe, then the model, were chosen by validation IoU at the final epoch. The chosen model was then trained on all training tiles and tested once.

**Metrics:** IoU, F1, precision and recall are computed over all test pixels pooled. "IoU per tile" is the mean of each tile's own IoU.

## Results on the random split

On the 149 random test tiles, the new approach scores highest, and the three paper models trained here are within 1.7 points of each other. MSResNet-34 and U-Net+ were not trained.

| Model | Parameters | Training time | IoU | F1 | IoU with test-time flips | Paper: IoU / F1 |
| --- | --: | --: | --: | --: | --: | --: |
| U-Net + EfficientNet-B0 (new approach, 25 epochs) | 6.3 M | 4.7 h | **93.6%** | **96.7%** | **93.9%** | — |
| SegFormer-B0 | 3.7 M | 5.6 h | 92.2% | 95.9% | 92.4% | 83.4% / 94.1% |
| DeepLabV3+ | 26.7 M | 14.5 h | 92.0% | 95.8% | 92.5% | 81.6% / 92.0% |
| PSPNet | 24.3 M | 6.0 h | 90.6% | 95.0% | 90.8% | 82.3% / 93.0% |
| MSResNet-34 | 27.2 M | not run | — | — | — | 84.1% / 95.4% |
| U-Net+ | 17.5 M | not run | — | — | — | 83.2% / 93.6% |

The paper models were trained for 60 epochs under the reduced paper protocol. DeepLabV3+, last in the paper, ties SegFormer-B0 here: 0.2 points apart, with a 95% site-level interval of −2.3 to +2.2. The new approach leads SegFormer-B0 by 1.4 points (−0.7 to +3.7) and DeepLabV3+ by 1.6 points (+0.0 to +3.0), with a quarter of DeepLabV3+'s parameters and a third of its training time. DeepLabV3+ is also the slowest to predict on this CPU, at 1.3 tiles per second against 2.7 to 3.7 for the others. Averaging 4 flipped predictions adds 0.2 to 0.5 points of IoU to every model.

**Why IoU is 8 to 10 points above the paper's while F1 is only 2 to 4 points above:** over pooled pixels, F1 fixes IoU (IoU = F1 / (2 − F1)). The paper's F1 values therefore imply IoUs of 85 to 91%, not the 82 to 84% it reports. Here IoU and F1 come from the same pixel counts, so 3.6 to 5.5 points of the IoU gap come from that mismatch, not from better models. On F1 the models here score 2 to 4 points above the paper, on a different test list, since the paper's was not kept.

## Choosing the new approach

The better training recipe at 0.59 m won the recipe search, and U-Net with an EfficientNet-B0 encoder won the model search. Both were judged on the 133 validation tiles, at the final epoch.

**Step 1: recipe** (SegFormer-B0, 25 epochs)

| Recipe | Validation IoU, final epoch | Best check on the way | Training time |
| --- | --: | --: | --: |
| Better: AdamW (learning rate 3 × 10⁻⁴, weight decay 10⁻⁴), cosine schedule, stronger augmentation (90° turns, colour jitter) | **94.3%** | 95.1% | 2.5 h |
| Paper: Adam, fixed learning rate 10⁻⁴, paper augmentation | 93.9% | 95.2% | 2.2 h |
| Better, at full 0.3 m resolution | 91.8% | 92.0% | 4.3 h |

With the paper's fixed learning rate, validation IoU swung between 86.5% and 95.2% from one check to the next. At 0.3 m a 256-pixel crop covers 1/15 of a tile instead of 1/4, which likely explains its loss within this budget.

**Step 2: model** (better recipe, 25 epochs)

| Model (ImageNet-pretrained encoder) | Validation IoU, final epoch | Parameters | Training time |
| --- | --: | --: | --: |
| U-Net + EfficientNet-B0 | **95.6%** | 6.3 M | 4.3 h |
| SegFormer-B2 | 94.8% | 24.7 M | 5.0 h |
| U-Net + ResNet-34 | 94.3% | 24.4 M | 6.2 h |
| SegFormer-B0 (from step 1) | 94.3% | 3.7 M | 2.5 h |

U-Net + EfficientNet-B0 improved at every check (92.8% to 95.6%), while SegFormer-B2 dipped to 90.6% halfway. UPerNet + ConvNeXt-T was measured too slow for this CPU (29 minutes per pass over the training tiles) and was not trained.

## Results on new places

On 165 tiles from 26 sites never seen in training, the new approach and SegFormer-B0 tie at about 90.5% IoU. They differ in the kind of mistake they make.

| Model | IoU | F1 | Precision | Recall | IoU per tile | Epochs |
| --- | --: | --: | --: | --: | --: | --: |
| U-Net + EfficientNet-B0 (new approach) | 90.5% | 95.0% | 94.8% | 95.2% | 87.2% | 25 |
| SegFormer-B0 (paper recipe) | 90.4% | 95.0% | 97.8% | 92.3% | 86.2% | 60 |

Tile by tile, the new model is better on 67 tiles, worse on 70 and equal on 28. Resampling whole sites gives a 95% interval of −0.5 to +0.6 points for the IoU difference.

SegFormer-B0 is cautious: what it marks is almost always water, but it misses about 8% of the water. The new model's errors are balanced at about 5% each way. Both score 2 to 3 points of IoU lower than on the random split, though the two test sets hold different tiles.

## Results by scene category

On new sites, both models score 95 to 98% IoU on ponds, lakes and creeks, but only 77 to 78% on ocean/coastal water and 87% on rivers.

Pooled IoU per category on new sites (165 tiles):

| Category | Tiles | IoU, new approach | IoU, SegFormer-B0 |
| --- | --: | --: | --: |
| Pond | 26 | 97.4% | 97.7% |
| Lake | 26 | 96.1% | 96.7% |
| Creek | 24 | 95.6% | 95.9% |
| Lagoon | 13 | 94.6% | 95.7% |
| Harbor / shipyard | 23 | 90.7% | 90.0% |
| River | 28 | 86.7% | 86.4% |
| Ocean / coastal | 25 | 78.0% | 76.8% |

The two models are within about 1 point in every category. On the random split, the new approach gained most on lakes (97.2% vs 91.9% for SegFormer-B0) and rivers (94.0% vs 91.3%).

**Hardest tiles on new sites** (both models fail on the same tiles):

| Tile | Category | IoU, new approach | IoU, SegFormer-B0 | What goes wrong |
| --- | --- | --: | --: | --- |
| `Utah_River_1261` | river | 0.4% | 11.0% | the shallow river is almost entirely missed |
| `NewHampshire_Lagoon_679` | lagoon | 7.6% | 10.0% | most of the water is missed |
| `Texas_Ocean_469` | ocean/coastal | 12.1% | 15.5% | murky brown coastal water is missed |
| `Texas_Ocean_1093` | ocean/coastal | 12.2% | 15.3% | murky brown coastal water is missed |
| `Texas_Ocean_223` | ocean/coastal | 21.2% | 28.9% | murky brown coastal water is missed |

On the random split, the worst tiles are `South-Carolina_Ocean_1295` (17.9%: a large area marked as water that the mask calls land), `Indiana_Lake_1386` (54.4%: false alarms) and `California_Harbor_742` (61.5%: 38% of the water missed).

## Caveats and what was not run

The numbers are solid enough to compare models on this dataset, but four limits apply.

- **Reduced protocol.** Training used 256-pixel crops on a CPU. Scores are close to, not one-to-one with, the paper's Table 4, and CPU speed says nothing about GPU speed or memory.
- **One run per model** (seed 42). Differences of 1 to 2 points are within noise, as the site-level intervals show.
- **The random split is optimistic.** Neighbouring tiles of one site fall on both sides, so the site hold-out is the realistic number for new places.
- **Removed tiles.** All runs trained before the 2 tiles were removed on 6 December 2026, so their training sets still include them. The random-split test set is unchanged; site hold-out scores use the 165 test tiles that remain.

**Not run**, after the study was stopped by decision: MSResNet-34 (about 15 hours on this CPU), U-Net+ (about 51 hours) and U-Net+ on held-out sites (about 51 hours). U-Net+ is the paper's own model, so that comparison is still open. The plain U-Net was not trained, as the paper uses it only as a speed reference.

## Next steps

1. Train U-Net+ and MSResNet-34 on a GPU (free Kaggle or Colab) with whole tiles, to complete the paper's benchmark.
2. Test full 0.3 m resolution with whole-tile training on the GPU.
3. Test the model on free NAIP aerial imagery (public domain, about 0.6 m per pixel, all of the US).
4. Add labelled examples of murky coastal water and shallow, algae-covered rivers.
5. Archive the release (masks, metadata, code and weights) on Zenodo with a DOI, with `site_holdout_v1` as the main benchmark.
