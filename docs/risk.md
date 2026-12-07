# From a velocity map to a ranked list of stretches

The radar gives a map of how fast the ground moves. Infrastructure owners need something else: a
short list of places to inspect first. This page explains how BhuDrishti gets from one to the
other, and what the result can and cannot say.

## What is ranked

* **Stretches:** railway and road lines from OpenStreetMap (mainline rail, metro, light rail;
  motorway, trunk, primary and secondary roads), cut into pieces of about **500 m**. OSM splits a
  line into many short "ways" at every bridge or tag change, so ways with the same type, name and
  number are joined before cutting. Double tracks and dual carriageways are separate OSM lines and
  stay separate, so the same place can appear twice in the list.
* **Neighbourhoods:** hexagons with a 300 m circumradius (about 0.23 km², roughly 37 pixels of
  80 m). Hexagons tile the map without gaps and every cell has the same size and shape.

**Never single buildings.** One 80 m pixel mixes dozens of buildings, roads and open ground, and the
velocity of a pixel is an average over all of them. Naming one building would claim a precision the
data do not have.

## What is measured for each stretch

The velocity map is **vertical, in cm/yr, negative = sinking** (line-of-sight values are converted
with the incidence angle, which assumes the ground moves only up or down; see
`docs/insar_primer.md`). Pixels inside a 100 m buffer around the stretch are used.

| Metric | Meaning |
|---|---|
| `coverage` | share of buffer pixels that survived masking (low coherence, water) |
| `mean_rate` | average vertical rate |
| `p10_rate` | the worst tenth: 10 % of pixels sink faster than this |
| `gradient` | how quickly the rate changes **along** the line, in mm/yr per 100 m (90th percentile of the centreline profile) |
| `mean_std` | average 1-sigma uncertainty of the rate |

Why the gradient matters: a whole district sinking evenly by 3 cm/yr bends nothing. A stretch where
one end sinks 3 cm/yr faster than the other end 300 m away bends rails, cracks pavements and
stresses bridge joints. That is **differential settlement**.

## The score

```
rate_score     = clip(-p10_rate / 5 cm/yr, 0, 1)
gradient_score = clip(gradient / 10 mm/yr per 100 m, 0, 1)
score          = 0.6 * rate_score + 0.4 * gradient_score        (0 = nothing seen, 1 = worst)
```

* **High** score >= 0.6, **Medium** >= 0.3, else **Low**.
* **Insufficient data** when coverage < 30 % or fewer than 3 pixels. Such stretches are never
  called "safe": decorrelated farmland or a river crossing simply gives no measurement.
* **Confidence** is "high" when the worst-tenth rate is at least 2 sigma from zero, else "low".
* Hexagons use the spread inside the cell (median minus worst tenth) instead of the gradient.

All of these numbers are in `configs/risk.yaml` and are written into every output's `meta.json`.
They are **judgement calls for screening**, chosen so that a stretch sinking about as fast as
Kapashera's published rate (> 11 cm/yr) is clearly High, and a stretch inside the noise is Low.
They are not engineering tolerances; railway and road authorities have their own, which depend on
the track or pavement type.

Because the rate score saturates at 5 cm/yr, two stretches that both sink faster than that are
separated by their gradient: the one sinking more unevenly ranks higher.

## Outputs

`bhudrishti risk <region> ...` writes to `results/<region>/risk/`:

* `stretches.geojson`, `hexagons.geojson` for the map (WGS84, simplified to 5 m);
* `top_stretches.csv`, the ranked list;
* `meta.json`, with the data source, period, settings, counts and attribution.

Map data: © OpenStreetMap contributors, available under the Open Database Licence (ODbL). The
stretch layer is derived from OSM and is shared under the same licence.
