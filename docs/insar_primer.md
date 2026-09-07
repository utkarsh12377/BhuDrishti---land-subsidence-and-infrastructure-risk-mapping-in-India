# InSAR primer for BhuDrishti

Short definitions of every radar term used in this project, in the order you meet them.

## Radar basics

- **SAR (Synthetic Aperture Radar).** A satellite sends microwave pulses sideways to the ground
  and records the echo. It works at night and through cloud, unlike optical cameras.
- **Wavelength.** Length of one radar wave. Sentinel-1 uses **C-band, about 5.55 cm**. NISAR uses
  **L-band, about 24 cm**. Longer waves pass through vegetation better and stay coherent for
  longer, but each phase cycle corresponds to more ground motion, so small motions are harder to see.
- **Amplitude and phase.** Each radar pixel is a complex number. Amplitude is how strong the echo
  is. Phase is where in its cycle the wave was when it came back; it encodes distance.
- **SLC (Single Look Complex).** The full-resolution complex image (amplitude + phase) for one pass.
- **Ascending / descending.** The satellite crosses the equator going north (ascending) or south
  (descending). The two directions look at the ground from opposite sides.
- **Track / relative orbit / frame.** Sentinel-1 repeats the same path every 12 days. The path
  number is the relative orbit (track); a frame is a fixed along-track slice of that path. To build a
  time series you must use **one track and one frame**, so every image has the same viewing geometry.
- **Burst / IW.** Sentinel-1 images in Interferometric Wide (IW) mode, split into three sub-swaths
  (IW1-IW3), each split along track into ~20 km bursts.

## Interferometry

- **Interferogram.** Pixel-by-pixel phase difference between two SAR images of the same place taken
  at different times. If the ground moved towards or away from the satellite, the phase changed.
- **Wrapped phase.** Phase is only known modulo 2π, so it appears as repeating colour fringes.
- **Unwrapping.** Adding the right multiple of 2π to each pixel to turn fringes into a continuous
  surface. Errors here show up as jumps of exactly one wavelength-cycle.
- **Phase to displacement.** One full 2π cycle = half a wavelength of motion along the line of
  sight (the wave travels there and back): `d_LOS = -λ/(4π) · φ`. For Sentinel-1 one fringe is about
  2.8 cm. For NISAR it is about 12 cm.
- **Coherence (0-1).** How similar the radar echoes from a pixel are between the two dates. High
  (> 0.5) means the phase is trustworthy. Low means the phase is noise (vegetation change, ploughed
  fields, water). **We mask low-coherence pixels** instead of interpreting them.
- **Temporal baseline.** Time between the two images. Longer means more motion to measure but lower
  coherence.
- **Perpendicular baseline.** Distance between the two satellite positions, measured across the look
  direction. Large values make the phase sensitive to DEM errors and reduce coherence.
- **DEM (Digital Elevation Model).** Ground height map, used to remove the topographic part of the
  phase. Remaining DEM errors leak into the phase in proportion to the perpendicular baseline.
- **Connected components.** Groups of pixels the unwrapper joined into one continuous surface.
  Different components may be offset from each other by an unknown multiple of 2π.

## Geometry

- **LOS (line of sight).** The straight line from the ground pixel to the satellite. InSAR only
  measures motion **along this line**, as a single number per pixel.
- **Incidence angle.** Angle between the LOS and the local vertical, typically 30-46° for
  Sentinel-1. Steeper LOS means more sensitivity to vertical motion.
- **LOS vs vertical.** If the ground only moves vertically by `d_v` (true for most groundwater
  subsidence), the LOS change is `d_LOS = d_v · cos(θ)`. So `d_v = d_LOS / cos(θ)`, and vertical
  rates are 15-40% larger than LOS rates. This assumption fails where there is horizontal motion
  (landslides, the edges of deep bowls). With **both ascending and descending** data you can solve
  for vertical and east-west motion separately and drop the assumption.
- **Sign convention.** In this project, negative vertical velocity means the ground is sinking.
  MintPy reports LOS velocity as positive towards the satellite (uplift-like) and negative away
  from the satellite (subsidence-like).

## Time series

- **SBAS (Small BAseline Subset).** Make many interferograms between pairs of dates that are close in
  time and orbit, then solve a least-squares problem for the displacement at every date. Redundant
  pairs average out noise.
- **Network.** The graph of which dates are paired. Gaps (disconnected subsets) make the inversion
  ill-posed.
- **Temporal coherence.** MintPy's measure (0-1) of how consistent a pixel's interferograms are with
  the solved time series. Used as a second quality mask.
- **Reference point.** InSAR measures **relative** motion only. Every map is set to zero at one
  chosen pixel (or small area). That pixel must be **stable, highly coherent and outside the
  deforming zone**, or the whole map is biased by its motion. See `docs/reference_point.md`.
- **Reference date.** The time series is set to zero at the first acquisition (or a chosen date).
- **Velocity.** Slope of a straight-line fit to each pixel's displacement time series, in cm/year.

## Noise sources (what the U-Net must remove)

- **Atmospheric phase screen (APS).** The radar signal slows down in water vapour. Two parts:
  - **Turbulent:** random, spatially correlated blobs from moving weather. Different on every date.
  - **Stratified:** correlated with ground height (more air above valleys than mountains).
  Both look like real motion in a single interferogram, which is why one interferogram is not enough.
- **Ionosphere.** Free electrons in the upper atmosphere delay the signal. This matters much more
  for L-band (NISAR) than C-band; NISAR GUNW files include an ionospheric phase screen layer.
- **Orbital ramp.** Small orbit errors leave a planar tilt across the image.
- **Decorrelation noise.** Random phase noise in pixels whose coherence is low.
- **Unwrapping errors.** Patches that are off by a whole 2π cycle.

## Products and tools used here

- **HyP3.** ASF's free cloud service that turns pairs of Sentinel-1 SLCs into interferograms
  (we use the `INSAR_GAMMA` job type), with a monthly credit budget per user.
- **GUNW.** *Geocoded UNWrapped interferogram*: a ready-made unwrapped interferogram on a map grid.
  NISAR publishes its L-band GUNW products as HDF5 files.
- **MintPy.** Open-source Python package that runs SBAS time-series analysis on stacks of
  interferograms, with atmospheric and topographic corrections. It is our **baseline**.
- **ERA5 / PyAPS.** Weather-model reanalysis used by MintPy to predict and remove tropospheric delay.
- **GACOS.** A free online tropospheric correction service (manual request per date).
