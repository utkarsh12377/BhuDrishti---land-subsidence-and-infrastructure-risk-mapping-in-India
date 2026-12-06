# HyP3 credit and download budget

Generated from **live ASF burst searches on 2026-12-18** (`bhudrishti plan ...`). Searching costs
nothing; **nothing has been submitted**. Costs use the HyP3 credit table checked the same day
(`INSAR_ISCE_MULTI_BURST`, 20x4 looks, 80 m pixels: 1-4 burst pairs = 1 credit per interferogram).
Network: each date paired with its next 3 dates within 60 days, plus ~1-year pairs.

| # | Region / period | Track | Bursts | Dates | Pairs | Credits | Download (estimate) |
|---|---|---|---|---|---|---|---|
| 1 | Kapashera 2014-10 .. 2020-12 | Ascending 27 | `027_056011_IW2`, `027_056012_IW2` | 149 | 528 | 528 | ~8.1 GB |
| 2 | Kapashera 2014-10 .. 2020-12 | Descending 136 | `136_290876_IW1`, `136_290877_IW1` | 155 (1 dropped) | 551 | 551 | ~8.5 GB |
| 3 | Kapashera 2024-01 .. 2026-12 | Ascending 27 | same as 1 | 88 | 317 | 317 | ~4.9 GB |
| 4 | Kapashera 2024-01 .. 2026-12 | Descending 136 | same as 2 | 78 | 276 | 276 | ~4.3 GB |
| 5 | Kurukshetra 2024-01 .. 2026-12 | Ascending 27 | `027_056019..056022_IW2` | 88 | 317 | 317 | ~9.8 GB |
| 6 | Kurukshetra 2024-01 .. 2026-12 | Descending 136 | `136_290866..290869_IW2` | 78 (1 dropped) | 276 | 276 | ~8.5 GB |
| | **Total** | | | | **2,265** | **2,265** | **~44 GB** |

- Monthly allowance: **8,000 credits**, so everything fits in one month (28% of it).
- The download sizes are **my estimate from pixel counts**; ASF does not publish product sizes.
  The first products will be measured and this table updated.
- Download links expire **14 days** after processing, so each batch must be downloaded promptly.
- Raw SLCs are never downloaded (about 4.4 GB each, about 1.3 TB for run 1 alone).
- Recent dates include Sentinel-1C and 1D acquisitions alongside 1A (live search). Mixed-satellite
  pairs are processed the same way; check the first few for anomalies.

## Proposed order (each needs your OK before submission)

1. **Pilot:** 10 pairs from run 1 = **10 credits**, about 150 MB. Measures the real product size and
   checks the whole chain (download, clip, MintPy load).
2. **Milestone 1 (go/no-go):** the rest of run 1 = 518 credits. Enough to show the Kapashera bowl.
3. Run 2 (descending) for the vertical/east decomposition.
4. Runs 3-6 when NISAR work starts (they overlap the NISAR period).

Submit with `bhudrishti submit data/work/<region>/<track>/plan.json`. It prints the cost and waits
for you to type `yes`.

## NISAR (no HyP3 credits)

NISAR GUNW products are already processed by the mission; downloading them costs no credits but
needs an Earthdata login (`.netrc`).

| Region | Chain used | Products | Whole files | What we read |
|---|---|---|---|---|
| Kapashera | D034/F074, last 14 dates | 13 | ~29 GB | AOI window only; measured on the first file, then you are asked |
| Kurukshetra | A055/F017, last 15 dates within 180 days | 14 | ~31 GB | same |

My expectation for an AOI read is tens of MB per product (three 80 m layers over ~20x20 km plus
HDF5 metadata), but that is **an estimate until the first read is measured**.
