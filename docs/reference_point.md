# How the reference point is chosen

## Why it matters

Interferometry measures **differences**. Every velocity map is relative to one reference pixel (in
practice a small window), which is set to zero. If the reference itself sinks at 3 cm/year, the
whole map shifts up by 3 cm/year: real subsidence looks smaller and stable ground looks like it is
rising. A bad reference is the most common way to get a believable but wrong InSAR map.

## Rules (implemented in `bhudrishti.insar.reference.choose_reference`)

1. **Coherent window.** Every pixel in a 5 x 5 window (400 m x 400 m at 80 m spacing) must pass the
   coherence threshold. We start at 0.85, MintPy's default `mintpy.reference.minCoherence`. Built-up
   areas keep high coherence, so the reference usually lands on a stable settlement.
2. **Away from known deformation.** Pixels within 5 km of a known or suspected deformation centre
   are excluded. For Kapashera that is the published bowl location. For Kurukshetra it is the city
   centre, where pumping is heaviest, until a first pass shows where the motion is.
3. **Inside the reference search box** in `configs/regions.yaml`.
4. **Locally smooth.** After a first-pass inversion we re-choose the reference, penalising windows
   whose velocity varies (0.1 coherence is traded for 1 cm/year of spread).
5. **Relax, don't guess.** If nothing passes, the threshold drops in steps (0.80 ... 0.60) and the
   value actually used is written to the run log.

The chosen pixel, its coherence, the threshold used and its distance from the nearest
deformation centre are printed by `ReferenceChoice.explain()` and saved with each run, then passed
to MintPy as `mintpy.reference.lalo`.

## Checks after choosing

- **Sensitivity test:** rerun with the 2nd and 3rd best candidates. If the Kapashera rate changes by
  more than 0.5 cm/year, the reference is not stable enough, and we report that.
- **Groundwater sanity check:** the reference should not sit in a CGWB block where water levels are
  falling fast.
- **Stable area statistics:** the median velocity of all high-coherence pixels more than 10 km from
  the bowl should be close to 0. A clear offset suggests the reference moves.

## What we cannot know

Without GNSS stations we cannot prove the reference is absolutely stable. All rates are therefore
**relative to the reference area**, and the website and paper say so.
