# Data in this folder

* `*/osm_lines.geojson` and any `stretches.geojson`: derived from OpenStreetMap.
  © OpenStreetMap contributors. Available under the Open Database Licence (ODbL 1.0),
  https://opendatacommons.org/licenses/odbl/ ; see https://www.openstreetmap.org/copyright .
  These derived layers are shared under the same licence.
* `regions.json`: study areas and the published benchmark (Garg et al. 2022, Sci Rep 12:651,
  doi:10.1038/s41598-021-04193-9). The benchmark is the paper's result, not ours.
* `simulated/`: SIMULATED data from `bhudrishti.sim`. Not a real place.
* Real velocity layers (when present) come from Copernicus Sentinel-1 data processed by ASF HyP3
  and MintPy, or NISAR data (NASA/JPL-Caltech, ISRO) from ASF, as stated in each `meta.json`.

Regenerate with `bhudrishti web-export`.
