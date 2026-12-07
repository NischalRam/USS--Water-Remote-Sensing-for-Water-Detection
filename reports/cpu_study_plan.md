# CPU study: training USS-Water models on this machine

Started 2026-12-03. Runs in the background with `tools/run_study.py`. Logs and scores of every run are in `results/cpu_study/` of the public repository, the weights on its Releases page.

**Paused on 2026-12-06** after DeepLabV3+, by the authors' decision, to write up the results. MSResNet-34, U-Net+
and U-Net+ on the site hold-out were not run. Starting the queue again (command below) would continue with
MSResNet-34.

## Why a reduced protocol

This machine has no usable GPU. Its two AMD Radeon R7 370 cards are not supported by PyTorch (no CUDA, no
ROCm). The CPU is a 4-core Intel Xeon E5-1620 v2 (2013, no AVX2). Measured at the paper's settings (512 × 512 input, 60
epochs), the full benchmark would take about a month per split (U-Net+ alone about 9 days).

**Reduced paper protocol:** everything as in the paper (Adam, learning rate 1e-4, BCE + Dice loss, batch size 8,
60 epochs, flips / ±15° rotation / ±10% brightness, tiles resized to 512 × 512 = 0.59 m per pixel, threshold 0.5,
the final model is tested on whole tiles), **except that each training step sees a random 256 × 256 crop of
the resized tile** instead of the whole tile. Same number of steps and the same pixel scale, but 4× less compute.
Scores are therefore not one-to-one comparable with the paper's Table 4, and CPU speed says nothing about
GPU speed.

The vanilla U-Net is not trained (the paper lists it only as an efficiency reference, and it is the slowest
model here). Its parameter count and speed are still reported.

## New approach

Chosen on a **validation set** (10% of the training tiles); the test set is never used to choose. The score that
counts is the validation IoU of the **final** epoch, because the final model is what the follow-up runs use.
(Changed on 2026-12-04 from the best epoch along the way, after the first runs showed that this number jumps by
several points between checks with a constant learning rate, so the best check mostly picks a lucky moment.)

1. **Recipe** (with SegFormer-B0, 25 epochs): the paper recipe; a "better" recipe (AdamW, learning rate 3e-4,
   weight decay 1e-4, cosine schedule, stronger augmentation with 90° turns and colour jitter); and the better recipe
   at **full 0.3 m resolution** (no downsizing; training crops are 256 × 256 of the original tile).
2. **Encoder**, with the winning recipe: U-Net + ResNet-34, U-Net + EfficientNet-B0, SegFormer-B2 (all with
   ImageNet weights). UPerNet + ConvNeXt-T was measured too slow for this CPU (29 minutes per pass over the training set).
3. The winner is retrained on all training tiles and tested once on `random_image_v1`, with and without
   test-time flips, and also trained and tested on `site_holdout_v1` (sites never seen in training).

## Queue and rough timing (measured speeds, machine otherwise idle)

| step | runs | about |
|---|---|---:|
| pilot | SegFormer-B0, 2 epochs | 15 min |
| paper models, light | SegFormer-B0, PSPNet | 10 h |
| recipe selection | SegFormer-B0 × 3 recipes | 5 h |
| encoder selection | U-Net-ResNet34, U-Net-EffB0, SegFormer-B2 | 15 h |
| new approach | final model, random split + site hold-out | 6–12 h |
| site hold-out baseline | SegFormer-B0 (paper protocol), to compare with the new approach on new sites | 6 h |
| paper models, heavy | DeepLabV3+, MSResNet-34, U-Net+ | 80 h |
| site hold-out | U-Net+ (paper protocol) | 50 h |

The first result from the new approach should arrive after about 1.5–2 days, all paper models after about 5 days,
and everything after about 7–8 days. The last run (U-Net+ on site hold-out, about 50 h) can be dropped if needed.

## Commands

```bash
.venv/bin/python tools/run_study.py status     # what is done, running, waiting
.venv/bin/python tools/run_study.py summary    # results table -> reports/cpu_study_results.csv / .md
tail -f runs/cpu_study/log.txt                 # live log
# restart after a reboot or crash (finished runs are skipped, the current one resumes):
setsid nohup nice -n 10 .venv/bin/python tools/run_study.py run >> runs/cpu_study/log.txt 2>&1 < /dev/null &
# stop:
pkill -f "tools/run_study.py run"
```

## Known caveats

* Two tiles whose masks miss visible water (`Utah_River_1336`, `Florida_Creek_1410`) were removed from the
  dataset on 2026-12-06, during the DeepLabV3+ run. All finished runs trained with them (1,334 training
  tiles); runs started later train without them (1,332). The random-split test set is unchanged (149 tiles).
  On `site_holdout_v1`, Utah_River_1336 was a test tile: the earlier site hold-out runs were tested on 166
  tiles, later ones on 165, so compare them on the 165 (recompute from `test_per_tile.csv`).
* `random_image_v1` puts neighbouring tiles from the same site on both sides, so its scores are optimistic;
  `site_holdout_v1` is the honest number for new places.
* The paper's original test split was not kept, so even a full-protocol run would not reproduce Table 4 exactly.
