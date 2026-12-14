# Results so far (honest status, 18 Dec 2026)

## Real data

**No real velocity map has been produced yet.** Nothing has been submitted to HyP3 (it needs your
approval of the credit plan in `docs/budget.md`), and NISAR downloads need an Earthdata login
(`.netrc`). What *is* real so far:

| Item | Result | How to reproduce |
|---|---|---|
| Sentinel-1 coverage | Kapashera: ascending track 27 and descending track 136, 2014-2020, about 150 dates each | `bhudrishti search kapashera --bursts` |
| HyP3 plan | 2,265 interferograms = 2,265 credits (28 % of one month), about 44 GB (estimate) | `bhudrishti plan ...`, `docs/budget.md` |
| NISAR availability | Kapashera: longest continuous chain 14 dates over 180 days; Kurukshetra: 16 dates over 192 days | `bhudrishti nisar-search <region>`, `docs/data_sources.md` |
| Infrastructure | Kapashera: 1,967 OSM ways (rail 115 km, metro 284 km of track, major roads 778 km); Kurukshetra: 1,004 ways (rail 228 km, roads 672 km) | `bhudrishti osm <region>` |

The website shows these real layers and marks both regions **"results pending"**.

## Simulated experiment, run 1 (laptop CPU)

Setup: U-Net trained on 1,500 simulated Sentinel-1 scenes for 12 epochs, then fine-tuned on 800
simulated NISAR scenes for 6 epochs; tested on 150 held-out simulated scenes per test set. All
numbers are LOS velocity in cm/yr on **simulated data**. Full table: `results/simulated/metrics.md`.

| Test set | Method | RMSE | RMSE on sinking pixels | F1 (sinking) |
|---|---|---|---|---|
| NISAR, 5 dates (~2 months) | Classical baseline | 18.72 | 18.80 | 0.11 |
| NISAR, 5 dates | U-Net, fine-tuned | 0.82 | 3.23 | 0.00 |
| NISAR, 15 dates (~6 months) | Classical baseline | 3.78 | 4.11 | 0.16 |
| NISAR, 15 dates | U-Net, fine-tuned | 0.77 | 2.99 | 0.18 |

### What it means

**The U-Net did not learn the task in this run, and its low overall RMSE is misleading.**

* It predicts almost zero everywhere. Most simulated pixels are stable, so "always zero" already
  scores an RMSE of about 0.83 cm/yr, which is what the U-Net gets.
* On the pixels that actually sink, its error stays near 3 cm/yr whatever the record length, and
  its F1 score for finding them is 0.0-0.2. In the example scene
  (`results/simulated/example_nisar_scene.png`) the U-Net map is nearly flat, although its
  uncertainty map is highest exactly where the bowl is.
* The classical baseline (height-correlation correction + straight-line fit on the same input) is
  very noisy, but its noisy map does show the bowl.
* **Neither method is good enough yet.** If the comparison stopped here, the honest summary
  would be: no method recovers reliable rates from 2-6 months of simulated data.

### Checks that were run to find out why

1. **Do the inputs carry the target?** With all atmospheric and orbital noise switched off, a
   straight-line fit to the true deformation recovers the true rate exactly, and the residual per
   interferogram is the 2-4 mm of decorrelation noise the simulator adds on purpose. So inputs and
   labels are aligned; there is no bookkeeping bug.
2. **Can the network learn at all?** On noise-free simulations it does: validation RMSE fell from
   0.83 to 0.49 cm/yr in 8 short epochs (the baseline gets 0.54 on the same data).
3. **Is it just under-trained?** A 30-epoch run on the realistic simulations (plain MSE loss)
   lowered the *training* error from 0.69 to 0.53 while the *validation* RMSE stayed at
   0.80-0.84. The network memorises 1,500 scenes instead of learning something general.

### Why this is hard, in plain words

Over 2-6 months, the atmosphere adds 3-20 mm of delay to each radar date, while a 3 cm/yr bowl
moves only 5-15 mm in the same time. Without many examples to learn the difference in *shape*
(bowls are round and steady; weather patterns change every date), the safest answer for the
network is "no motion".

### Next run (GPU, `scripts/kaggle_train.py`)

* fresh simulated scenes every epoch (no fixed training set, so nothing to memorise), at least
  20,000 per epoch;
* more epochs and the same held-out test seeds, so the comparison with run 1 is fair;
* the result is reported here whichever way it goes. If the baseline still wins on the sinking
  pixels, that is the finding.
