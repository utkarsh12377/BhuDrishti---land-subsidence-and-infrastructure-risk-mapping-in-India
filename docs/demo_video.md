# Demo video plan (3-4 minutes)

For: examiners and viewers who know some programming but not radar. Record with OBS (free) at
1080p; narrate over the screen. Record **after** real results exist; until then, the parts marked
*(pending)* are skipped, never mocked.

| Time | Show | Say (in plain words) |
|---|---|---|
| 0:00-0:20 | Website, Kapashera map | "Parts of Delhi are sinking by over 11 cm a year because groundwater is pumped out faster than rain refills it. Railways and roads cross these areas." |
| 0:20-0:50 | `docs/insar_primer.md` figure or a fringe image | "Radar satellites measure distance to the ground very precisely. Comparing two passes shows millimetres of motion. Weather in the air adds noise of the same size." |
| 0:50-1:30 | Terminal: `bhudrishti search`, `plan` (cost printout), `nisar-search` | "Everything uses free data. The tool shows the cost and size before any job and waits for a yes. NISAR, the new NASA-ISRO satellite, has only a few months of data, so the question is whether a model can read such a short record." |
| 1:30-2:10 | Simulator section of the website; `example_nisar_scene.png` | "We trained a network on simulated radar stacks. The first run failed: it learned to say 'no motion' everywhere. Here is how we found out, and what run 2 changes." *(Add run 2 result when it exists, whichever way it goes.)* |
| 2:10-2:50 | *(pending)* Real velocity map and benchmark comparison | "Our Sentinel-1 result for Kapashera compared with the published rate." |
| 2:50-3:30 | *(pending)* Stretch ranking, hover a High stretch | "Each 500 m stretch gets a screening score from how fast and how unevenly it sinks. It says where to inspect first, never which building is unsafe." |
| 3:30-3:50 | README, GitHub | "All code and data sources are open. Thanks to ASF, NASA, ISRO, ESA Copernicus and OpenStreetMap contributors." |

Checklist before publishing: no credentials or `.netrc` on screen; every simulated frame shows the
SIMULATED banner; numbers on screen match `results/`.
