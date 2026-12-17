# BhuDrishti

**Finding sinking ground under India's railways and roads with free satellite radar.**

*BhuDrishti* (भू-दृष्टि, "a view of the land") measures how fast the ground sinks, separates that
signal from atmospheric noise, and ranks railway and road stretches by how much they are exposed.
It uses only free data and tools: Sentinel-1 and NISAR radar, OpenStreetMap, a laptop and a free
Kaggle/Colab GPU.

> **Status, 18 Dec 2026.** The full pipeline is built and tested (200+ tests, no network needed).
> **No real velocity map has been produced yet:** Sentinel-1 processing waits for approval of the
> HyP3 credit plan, and NISAR downloads need an Earthdata login. The first simulated experiment ran
> on a laptop, and **the U-Net collapsed to predicting almost no motion**: its low error is an
> artefact, and it finds sinking pixels no better than the noisy baseline; see
> [docs/results.md](docs/results.md). Nothing on the website claims a result for a real place.

## The question

Groundwater pumping makes parts of Delhi NCR and Haryana sink by centimetres a year. Kapashera, near
Delhi airport, was measured sinking faster than 11 cm/yr between 2014 and 2020
([Garg et al. 2022](https://doi.org/10.1038/s41598-021-04193-9)). NASA-ISRO's NISAR satellite started
releasing L-band radar data in 2026, so only a few months exist. The research question is:

> Can a model trained on simulated data and long Sentinel-1 records recover reliable sinking rates
> from only a few months of NISAR data?

The answer is reported honestly, including if the classical baseline wins.

## Study areas

| Region | Why | Data found (live searches, Dec 2026) |
|---|---|---|
| **Kapashera**, Delhi NCR | Published benchmark (> 11 cm/yr) to check against | Sentinel-1 bursts on 2 tracks, ~150 dates each 2014-2020; NISAR chain of 14 dates over 180 days |
| **Kurukshetra**, Haryana | Groundwater extraction at 228 % of recharge, the highest in Haryana, and little published InSAR | Sentinel-1 bursts on 2 tracks; NISAR chain of 16 dates over 192 days |

How region 2 was chosen: [docs/region2_selection.md](docs/region2_selection.md).

## How it works

```
Sentinel-1 bursts ──HyP3──> interferograms ──MintPy──> long-record velocity (baseline, labels)
NISAR GUNW (AOI only, HTTP range reads) ──> short stack ──┬─> U-Net (trained on simulations) ─┐
                                                          └─> classical baseline ─────────────┤
                                                                                              v
OpenStreetMap rail + roads ──> 500 m stretches, 300 m hexagons ──> screening score ──> map + API
```

* **Masking:** pixels with low coherence (fields, water) or broken unwrapping are removed, never
  filled in.
* **Reference point:** a stable, coherent pixel at least 5 km from known subsidence, chosen and
  explained automatically ([docs/reference_point.md](docs/reference_point.md)).
* **Line of sight vs vertical:** the radar sees motion along its viewing direction; vertical rates
  assume no horizontal motion, and both are reported ([docs/insar_primer.md](docs/insar_primer.md)).
* **Fair comparison:** model and baseline always see the same input; train/validation/test are split
  by region or by disjoint simulation seeds, never by random pixels.
* **Risk:** a transparent screening score for stretches and neighbourhoods, never single buildings
  ([docs/risk.md](docs/risk.md)).

New to radar? Start with [docs/insar_primer.md](docs/insar_primer.md); every term used here is
explained there.

## Quick start

```bash
git clone https://github.com/utkarsh12377/BhuDrishti---land-subsidence-and-infrastructure-risk-mapping-in-India.git
cd BhuDrishti---land-subsidence-and-infrastructure-risk-mapping-in-India
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[data,ml,api,dev]"
pytest                                                  # no network or login needed
```

Look at the website locally:

```bash
uvicorn bhudrishti.api.app:app        # http://127.0.0.1:8000  (or: docker compose up)
```

### Earthdata login (only for downloads)

Create a free account at <https://urs.earthdata.nasa.gov>, then put the credentials in a local
`~/.netrc` (Windows: `%USERPROFILE%\_netrc`) that **never goes into Git**:

```
machine urs.earthdata.nasa.gov login YOUR_USERNAME password YOUR_PASSWORD
```

`bhudrishti check-auth` confirms it is found without printing it. Searching needs no login.

## Workflow

Every step that costs credits or downloads a lot prints its size first and waits for you to type
`yes`.

```bash
# Sentinel-1 long record (baseline and training labels)
bhudrishti search kapashera --bursts
bhudrishti plan kapashera -d ascending -p 27          # network, credits, download estimate
bhudrishti submit data/work/kapashera/A027/plan.json --limit 10   # pilot, asks first
bhudrishti download kapashera -d ascending -p 27
bhudrishti prepare-mintpy kapashera -d ascending -p 27
smallbaselineApp.py mintpy_work/kapashera_A027/kapashera_A027.cfg --work-dir mintpy_work/kapashera_A027
bhudrishti compare kapashera -d ascending -p 27       # sign check + benchmark comparison

# NISAR short record
bhudrishti nisar-search kapashera
bhudrishti nisar-fetch kapashera                     # measures the first AOI read, then asks
bhudrishti nisar-run kapashera --checkpoint runs/sim/nisar_ft/best.pt

# Infrastructure and website
bhudrishti osm kapashera
bhudrishti risk kapashera --mintpy -d ascending -p 27
bhudrishti web-export

# Simulated experiment (CPU smoke run, or GPU: scripts/kaggle_train.py)
python scripts/experiment_sim.py
```

MintPy runs best on Linux; [scripts/colab_mintpy.py](scripts/colab_mintpy.py) runs it on Colab or
Kaggle. Budget and the proposed submission order: [docs/budget.md](docs/budget.md) (2,265 credits,
28 % of one month's free allowance, about 44 GB).

## Repository layout

```
src/bhudrishti/
  data/       ASF search, HyP3 jobs and budget, NISAR GUNW reader, HTTP range reads, DEM, .netrc check
  insar/      phase/LOS conversion, masking, reference point, SBAS inversion, MintPy I/O, checks
  sim/        simulator: deformation bowls, turbulent + stratified atmosphere, decorrelation
  ml/         features, U-Net with uncertainty, training, inference, baseline, metrics
  pipeline/   Sentinel-1, NISAR and risk pipelines
  risk/       OSM lines, stretches, hexagons, screening score
  context/    GPM IMERG rainfall, GRACE-FO water storage, CGWB well trends
  api/        FastAPI service
web/          static MapLibre site (GitHub Pages) and its exported data
configs/      regions and risk settings
docs/         method notes, data sources, budget, results
paper/        4-page paper draft
scripts/      experiment, Colab/Kaggle runners
```

## Data and credits

| Data | Source | Licence |
|---|---|---|
| Sentinel-1 | Copernicus, via ASF; processed by ASF HyP3 | Free and open (Copernicus) |
| NISAR GUNW | NASA/JPL-Caltech and ISRO, via ASF | Free, Earthdata login |
| DEM | Copernicus GLO-30 (AWS Open Data) | © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the EU and ESA |
| Railways, roads | © OpenStreetMap contributors | ODbL |
| Rainfall | GPM IMERG V07 (NASA GES DISC) | Free, Earthdata login |
| Water storage | JPL GRACE/GRACE-FO mascons RL06.3 v04 (PO.DAAC) | Free, Earthdata login |
| Basemap | OpenFreeMap / OpenMapTiles | © OpenMapTiles, © OpenStreetMap |

Facts about data versions, formats and limits were checked against the official documentation on
18 Dec 2026; each one is listed with its source in [docs/data_sources.md](docs/data_sources.md).

## Milestones

| # | Milestone | Target | Status |
|---|---|---|---|
| 1 | Kapashera sinking bowl from Sentinel-1 (go/no-go) | 1 Jan 2027 | Code ready; HyP3 pilot (10 credits) awaits approval |
| 2 | MintPy baseline with atmospheric correction | Jan 2027 | Config writer and comparison done; needs products |
| 3 | Simulator and U-Net | Feb 2027 | Built; CPU run 1: U-Net collapsed to near-zero, no better than baseline at finding sinking pixels; GPU run 2 ready |
| 4 | NISAR, uncertainty, region 2 | Mar 2027 | Search, AOI reads, chaining, inference done; needs login |
| 5 | Risk ranking, website, paper, demo | Apr 2027 | Built; website shows real layers and "results pending" |

## Licence

Code: MIT ([LICENSE](LICENSE)). Data layers derived from OpenStreetMap: ODbL.
