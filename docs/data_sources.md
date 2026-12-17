# Data sources (checked against official documentation)

Every fact below was read from the linked page on the date given. Re-check before large orders;
versions, costs and paths change.

## Sentinel-1 (C-band, ESA Copernicus, via ASF)

| Fact | Value | Source (checked 2026-12-18) |
|---|---|---|
| Search | Free, no login (asf_search) | https://docs.asf.alaska.edu/asf_search/searching/ |
| Download / HyP3 | NASA Earthdata Login via `.netrc` | https://hyp3-docs.asf.alaska.edu/using/authentication/ |
| One IW SLC scene | ~4.4 GB (`bytes` field of a real Kapashera result) | live asf_search query |

**Coverage over Kapashera, 2014-10-01 to 2020-12-31** (live asf_search query, 2026-12-18):

| Direction | Relative orbit | Frames | SLC scenes | First | Last |
|---|---|---|---|---|---|
| Ascending | 27 | 86, 87 | 149 | 2014-10-31 | 2020-12-22 |
| Descending | 136 | 495-499 | 155 | 2014-10-15 | 2020-12-30 |

Frame numbers change over the archive, but burst IDs do not, which is one reason we work with
bursts. Kapashera falls in bursts `027_056011_IW2`/`027_056012_IW2` (ascending) and
`136_290876_IW1` (descending). Burst products exist back to at least early 2015 (live query).

## HyP3 on-demand processing

| Fact | Value | Source (checked 2026-12-18) |
|---|---|---|
| Monthly allowance | 8,000 credits | https://hyp3-docs.asf.alaska.edu/using/credits/ |
| `INSAR_GAMMA` 20x4 / 10x2 looks | 10 / 15 credits per pair | same |
| Burst InSAR 20x4 (80 m) | 1-4 burst pairs: 1, 5-12: 5, 13-15: 10 credits | same |
| Burst InSAR 10x2 (40 m) | 1-3: 1, 4-9: 5, 10-15: 10 credits | same |
| Product expiry | download links valid 14 days | https://hyp3-docs.asf.alaska.edu/guides/insar_product_guide/ |
| Multi-burst job | 1-15 contiguous bursts on one path; neighbouring sub-swaths offset by at most one burst | https://hyp3-docs.asf.alaska.edu/guides/burst_insar_product_guide/ |
| Pixel spacing | 20x4: 80 m, 10x2: 40 m, 5x1: 20 m | same |
| Burst product layers | `_unw_phase.tif`, `_corr.tif`, `_conncomp.tif`, `_lv_theta.tif`, `_lv_phi.tif`, `_dem.tif`, `_amp.tif`, `_wrapped_phase.tif`; `_water_mask.tif` only when water masking is applied (multi-burst) | same |
| Look vectors | `lv_theta`: elevation angle, -π/2 (down) to π/2 (up); `lv_phi`: orientation angle, north = π/2; radians | https://hyp3-docs.asf.alaska.edu/guides/insar_product_guide/ |
| SDK | `hyp3_sdk` 7.7.8: `prepare_insar_isce_multi_burst_job(reference, secondary, name, apply_water_mask, looks)`, `submit_prepared_jobs`, `watch`, `Batch.download_files`, `check_credits`, `costs` | installed package, `inspect.signature` |

All HyP3 jobs are publicly visible, so job names must not contain personal information.

## MintPy (time-series baseline)

| Fact | Value | Source (checked 2026-12-18) |
|---|---|---|
| HyP3 loading | `mintpy.load.processor = hyp3`; GeoTIFFs clipped to their common overlap first | ASF tutorial `hyp3_insar_stack_for_ts_analysis.ipynb` (hyp3-docs repo) |
| Troposphere | `mintpy.troposphericDelay.method = pyaps / height_correlation / gacos / opera / no` | `smallbaselineApp.cfg` on MintPy `main` |
| Reference point | `mintpy.reference.lalo`, `.yx`, `.maskFile`, `.minCoherence` (default 0.85) | same |
| NISAR | `mintpy.load.processor = nisar`, reader `prep_nisar.py` | MintPy `main` |

ERA5 through PyAPS needs a free Copernicus CDS API key in `~/.cdsapirc` (a local file, kept out of
Git). `height_correlation` needs no account and is the default fallback here.

## NISAR (L-band, NASA-ISRO, via ASF)

| Fact | Value | Source (checked 2026-12-18) |
|---|---|---|
| BETA products | 23 Jan 2026 (samples), 27 Feb 2026 (>100,000 products) | https://nisar-docs.asf.alaska.edu/availability-overview |
| PROVISIONAL | released 20 Jul 2026, acquisitions from 17 Jun 2026 | same |
| VALIDATED | released 6 Nov 2026, acquisitions from 21 Oct 2026 | same |
| Permanent gap | 2026-07-27T22:03:25Z to 2026-08-10T00:55:27Z | same |
| Reprocessing | validated reprocessing of pre-21-Oct-2026 data planned for 2027 | same |
| GUNW | HDF5, UTM grid, unwrapped phase at 80 m, 12-day nearest-neighbour pairs, HH or VV, frequency A only | https://nisar-docs.asf.alaska.edu/gunw |
| Ionosphere | phase screen included but **not applied** to GUNW layers by default | same |
| Wavelength | L-band ~24 cm (we compute it from `centerFrequency` in each file) | https://science.nasa.gov/mission/nisar/ |
| Search | `asf.search(dataset='NISAR', processingLevel='GUNW', dataMaturity='VALIDATED')` | https://nisar-docs.asf.alaska.edu/asf-search , asf_search 14.1.2 constants |
| Download | Earthdata Login required | same |

**Your project brief said "public data starts June 2026".** That is the start of the PROVISIONAL
acquisition window. Pre-calibration BETA data were public from January 2026.

GUNW HDF5 paths (from MintPy's `prep_nisar.py`, which reads real GUNW files):

```
/science/LSAR/identification/referenceZeroDopplerStartTime
/science/LSAR/identification/secondaryZeroDopplerStartTime
/science/LSAR/identification/orbitPassDirection
/science/LSAR/GUNW/grids/frequencyA/centerFrequency
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/{POL}/unwrappedPhase
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/{POL}/coherenceMagnitude
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/{POL}/connectedComponents
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/{POL}/ionospherePhaseScreen
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/{POL}/xCoordinates
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/{POL}/yCoordinates
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/{POL}/projection   (EPSG code)
/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/mask
/science/LSAR/GUNW/metadata/radarGrid/incidenceAngle          (3-D cube: height, y, x)
/science/LSAR/GUNW/metadata/radarGrid/losUnitVectorX
/science/LSAR/GUNW/metadata/radarGrid/losUnitVectorY
/science/LSAR/GUNW/metadata/radarGrid/perpendicularBaseline
```

The official product specification (JPL D-102272) could not be read as text on 2026-12-18. The
reader in `bhudrishti.data.nisar` checks every path and fails with a clear message if one is
missing, rather than guessing.

### What is actually available over our regions (live ASF search, 2026-12-18)

`bhudrishti nisar-search <region>` repeats this. Records are VALIDATED + PROVISIONAL GUNW; a
"chain" is a run of pairs that join end to end (see `bhudrishti.pipeline.nisar`). Mean file size
is ASF's own `bytes` field.

| Region | GUNW records | Mean file | Longest chains (track/frame: dates, span) |
|---|---|---|---|
| Kapashera | 44 | 2.24 GB | D034/F074: 14 dates, 2026-06-16 .. 12-13 (180 d); D106/F074: 14 dates, 2026-05-28 .. 12-06 (192 d); A156/F016: 8 dates, 2026-09-17 .. 12-10 |
| Kurukshetra | 94 | 2.20 GB | A055/F017: 16 dates, 2026-06-06 .. 12-15 (192 d); D106/F073: 14 dates (180 d); D106/F074: 14 dates (216 d); D034/F073: 13 dates (180 d) |

Notes:

* Every long chain mixes PROVISIONAL (before 21 Oct 2026) and VALIDATED products; outputs record
  the mix in a `maturities` attribute.
* Some chains bridge the 27 Jul - 10 Aug 2026 gap with a 24-day pair; others break there.
* A few PROVISIONAL products have acquisitions before 17 Jun 2026 (as early as 4 May). They are
  real ASF records; we keep them and flag them.
* The model sees at most 15 dates spanning at most 180 days (16 twelve-day slots), so the most
  recent window of each chain is used.

### Reading only the study area

Whole files are 2.2-2.4 GB, so 14 of them would be about 31 GB. `HTTPRangeFile`
(`bhudrishti.data.remote`) lets h5py fetch only the HDF5 chunks that cover the AOI, through HTTP
range requests with the Earthdata session. `bhudrishti nisar-fetch` reads one file, prints how many
MB that actually took, and asks before reading the rest. Range requests on the redirected
download URL are standard HTTP; whether the NISAR bucket honours them will be confirmed on the
first real read (the code stops with a clear error if a server ignores the `Range` header).

### Height for NISAR: Copernicus GLO-30 DEM

GUNW files have no DEM on the 80 m grid, so `bhudrishti.data.dem` resamples the public Copernicus
GLO-30 DEM (Cloud Optimized GeoTIFF tiles, AWS Open Data, no login;
https://copernicus-dem-30m.s3.amazonaws.com/readme.html, checked 2026-12-18; tile URL pattern
verified with an HTTP HEAD request). It is a surface model (includes buildings), which is fine for
recognising height-correlated atmospheric delay. Attribution: "Produced using Copernicus
WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 provided under
COPERNICUS by the European Union and ESA; all rights reserved."

## Kapashera benchmark

Garg S, Motagh M, Indu J, Karanam V (2022). *Tracking hidden crisis in India's capital from space:
implications of unsustainable groundwater use.* Scientific Reports 12:651.
doi:10.1038/s41598-021-04193-9 (PMC8758763, CC BY).

From the abstract (Europe PMC record, read 2026-12-18): Sentinel-1, 2014-2020; "rates exceeding
11 cm/year in Kapashera"; about 3 cm/year in Faridabad; Dwarka shifting from subsidence to uplift.
**Not yet confirmed from the full text** (PMC served a captcha): exact dates, tracks, method,
whether 11 cm/year is LOS or vertical, and the reference area. `configs/regions.yaml` records the
component as `unknown` until it is checked. Our comparison reports both LOS and vertical.

## Infrastructure and context

| Data | Source | Licence / access |
|---|---|---|
| Railways, roads | OpenStreetMap via the Overpass API | ODbL, "© OpenStreetMap contributors" |
| Groundwater levels | CGWB / India-WRIS well data (manual CSV download) | Government of India open data |
| Total water storage anomaly | JPL GRACE/GRACE-FO mascons RL06.3 v04 CRI (`TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4`, PO.DAAC; one 44 MB file, 2002-04 .. 2026-10 on 18 Dec 2026). Measures all water, not groundwater alone; ~300 km mascons | Free, Earthdata Login |
| Rainfall | GPM IMERG V07: Final monthly `GPM_3IMERGM` (ends Sep 2025 per CMR on 18 Dec 2026), then Late daily `GPM_3IMERGDL` (near-real-time, to 16 Dec 2026) summed into months and labelled | Free, Earthdata Login |
