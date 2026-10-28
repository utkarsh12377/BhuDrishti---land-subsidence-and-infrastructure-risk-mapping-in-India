# MintPy baseline

The baseline is standard SBAS processing in MintPy. The deep-learning model must beat it to be
worth anything, and if it does not, we report that.

## Steps

1. `bhudrishti prepare-mintpy kapashera -d ascending -p 27 --tropo <method>` clips the products to a
   common grid, chooses the reference point (`docs/reference_point.md`) and writes
   `mintpy_work/kapashera_A027/kapashera_A027.cfg`.
2. Run MintPy (on Colab/Kaggle with `scripts/colab_mintpy.py`, or locally on Linux/WSL):
   `smallbaselineApp.py mintpy_work/kapashera_A027/kapashera_A027.cfg --work-dir mintpy_work/kapashera_A027`
3. `bhudrishti compare kapashera -d ascending -p 27` reads `velocity.h5`, masks with
   `maskTempCoh.h5`, converts LOS to vertical, runs the sign check and the benchmark comparison,
   and writes `results/kapashera/A027/summary.json`.

## Atmospheric correction options

We run the baseline **three times** and keep all three, so the effect of each correction is visible:

| Run | `--tropo` | Needs | Removes |
|---|---|---|---|
| B0 | `no` | nothing | nothing (SBAS averaging only) |
| B1 | `height_correlation` | nothing | stratified delay (phase vs height) |
| B2 | `pyaps` (ERA5) | free Copernicus CDS account; API key in `~/.cdsapirc` | stratified + part of turbulent, from a weather model |

GACOS (`--tropo gacos`) is also free but needs a manual request per date at gacos.net. It is
optional.

**Credentials:** the CDS key goes in a local `~/.cdsapirc` file, which is git-ignored. Never paste it
into a notebook cell that gets saved or shared. On Colab, upload the file at runtime or keep it in
your own Drive.

## Settings and why

| Setting | Value | Reason |
|---|---|---|
| `mintpy.network.coherenceBased` | yes, min 0.4 | drop pairs that are mostly noise (monsoon) |
| `mintpy.reference.minCoherence` | 0.85 | MintPy default; see reference point doc |
| `mintpy.networkInversion.minTempCoh` | 0.7 | MintPy default quality mask |
| `mintpy.topographicResidual` | yes | removes DEM-error phase that scales with perpendicular baseline |
| `mintpy.deramp` | no | a plane fit over a 20 km box would eat part of the bowl |
| `mintpy.subset.lalo` | region AOI | keeps runs small enough for Colab |

## Outputs we keep

`velocity.h5`, `timeseries*.h5`, `temporalCoherence.h5`, `maskTempCoh.h5`,
`inputs/geometryGeo.h5`, plus the config and `results/.../summary.json`. MintPy work folders are
git-ignored; the small summaries are committed.
