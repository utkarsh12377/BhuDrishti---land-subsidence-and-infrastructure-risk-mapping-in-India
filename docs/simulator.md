# Simulator

`bhudrishti.sim` makes stacks of unwrapped interferograms in which the true ground motion is known.
They are used to train the U-Net and to test it against the classical baseline.

> **All simulator output is synthetic.** Arrays carry `simulated=True`, datasets carry a `WARNING`
> attribute, and `bhudrishti.sim.guard.require_real` refuses to export them as real results. Figures
> made from them are titled "SIMULATED".

## What goes into one stack

| Component | Model | Default (assumption) | Why |
|---|---|---|---|
| Dates | regular 12-day revisit, 5% randomly missing | 16 dates (S1), 15 (NISAR) | matches both missions' repeat |
| Terrain | power-law field, beta = 3 | 5-40 m rms around 220 m | Indo-Gangetic plain is flat |
| Land cover | smooth random patches | 10-50% built-up | built-up keeps coherence |
| Ground motion | elliptical Gaussian bowls, vertical | 0-3 bowls, 0.5-15 cm/yr (log-uniform), sigma 2-12 px | Kapashera-like bowls |
| Seasonal motion | annual sine per bowl | up to 30% of the yearly rate | monsoon recharge rebound |
| Acceleration | 20% of bowls | 5-30% of the rate per year | pumping changes |
| Turbulent troposphere | power-law, beta = 8/3 (Kolmogorov) | 0.3-2 cm rms per date | the main nuisance |
| Stratified troposphere | coefficient x height | 1 cm per km std | small on flat ground |
| Ionosphere | power-law, beta = 3.5, long wavelength | 0.1 cm (C-band), 1.5 cm (L-band) | scales with 1/frequency^2 |
| Orbit ramps | plane per date | 2 mm corner to corner | precise orbits are good |
| DEM error | 3 m rms x per-date perpendicular baseline (70 m std) | sub-mm | Copernicus DEM quality |
| Coherence | exponential decay with time, urban vs farmland; Jul-Sep farmland loss | see `noise.py` | monsoon paddy decorrelation |
| Decorrelation noise | Cramer-Rao phase std, 20 looks | from coherence | standard |
| Unwrapping errors | whole-cycle patches in coherence < 0.35 | 10% of pairs | realistic failure mode |

Motion is purely vertical and converted to LOS with the scene's incidence angle. The label is the
**long-term linear vertical rate**, which is what a multi-year record measures, so seasonal motion
inside a short window is part of the problem, not part of the answer.

## Presets

- `SENTINEL1`: C-band (5.55 cm), incidence 30-46 degrees, C-band coherence model.
- `NISAR` / `nisar_config()`: L-band (24 cm), incidence 33-47 degrees, longer-lived farmland
  coherence, larger ionosphere, about 6 months of dates starting June 2026.

## Calibrating the assumptions (to do with real data)

Defaults are educated guesses. Once the pilot HyP3 products are in:

1. **Coherence:** fit the decay model to mean coherence vs temporal baseline, separately for
   built-up and farmland pixels (OSM land use), and per season.
2. **Atmosphere:** measure the rms and spectral slope of single-date residuals from the MintPy
   inversion over stable ground, and set `turbulence_rms_m` and `turbulence_beta` to match.
3. **Ionosphere (NISAR):** measure the rms of the GUNW `ionospherePhaseScreen` layer.

The fitted values will be written to `configs/simulator_calibrated.yaml` and used for the final
experiments; the paper will report both.
