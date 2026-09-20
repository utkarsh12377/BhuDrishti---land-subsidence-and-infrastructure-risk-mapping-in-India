# Choosing region 2 (Punjab or Haryana)

## What we want from region 2

1. **Heavy groundwater use**, so subsidence is likely enough to measure.
2. **Not already studied with InSAR**, so the result adds something new.
3. **Important rail and road lines** crossing it, so the risk ranking matters.
4. **Workable radar conditions:** flat farmland decorrelates in C-band but L-band (NISAR) copes
   better, which suits the research question.
5. **Different from Kapashera** (rural/peri-urban rather than dense urban), so it is a real
   transfer test for the model.

## Groundwater stress

CGWB's district-wise "stage of groundwater extraction" (annual extraction as a percentage of
annual extractable recharge; above 100% means over-exploited). Haryana values as reported by The
Tribune on 8 January 2025 from the CGWB report (most likely the 2024 assessment; the article does
not name the year):

| District | Stage of extraction | Already studied with InSAR? |
|---|---|---|
| **Kurukshetra** | **228.42%** (highest in Haryana) | none found |
| Panipat | 222.11% | none found |
| Gurugram | 212.77% | yes (Delhi NCR studies) |
| Kaithal | 190.24% | none found |
| Faridabad | 180.89% | yes (Garg et al. 2022) |
| Fatehabad | 176.99% | none found |
| Karnal | 173.85% | none found |

Source: https://www.tribuneindia.com/news/haryana/haryanas-60-48-groundwater-over-exploited-kurukshetra-worst-jhajjar-best-says-report
Primary report: CGWB, *Dynamic Ground Water Resources of Haryana* (2024),
https://www.cgwb.gov.in/cgwbpnm/publication-detail/1613. **Before citing in the paper, copy the
figure from the CGWB PDF table, not the newspaper.**

Punjab district figures could not be confirmed from a readable official source on 2026-12-18.
Ludhiana already has a Sentinel-1 subsidence study (Shankar, Singh and Chauhan 2024, Quaternary
Science Advances), so it does not meet criterion 2.

## Recommendation: Kurukshetra district, Haryana

- Highest stage of groundwater extraction in Haryana in the reported CGWB figures.
- No published InSAR subsidence study found for Kurukshetra, Thanesar, Pehowa or Shahabad.
  The nearest is a 2019 conference paper on Jagadhri (Yamunanagar district).
- The **Delhi-Ambala-Kalka rail main line** (Kurukshetra Junction) and **NH-44** run through it,
  so a sinking stretch would matter.
- Mostly rice-wheat farmland around a mid-sized city: a different landscape from Kapashera.

**Runner-up: Panipat** (222%, also on NH-44 and the Delhi-Ambala line, more industrial). Switching
is one edit: add a block to `configs/regions.yaml`.

## Risk to keep in mind

Rice paddies are flooded in the kharif season (June-October), which destroys C-band coherence for
months. Expect Sentinel-1 to work mostly in the city, villages, roads and rail embankments, with
gaps in the fields. That is exactly where NISAR's L-band should help, and is a fair test of the
research question.
