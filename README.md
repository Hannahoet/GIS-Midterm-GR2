<!-- DRAFT: written with AI help. The group must check, edit and own every sentence before submission. -->

# Residential functional units in Lend (Graz): reproducing polygon DBSCAN on OSM data

GST.200UB *Advanced GIS Analysis 2*, University of Graz, WS 2026 · Mid-term project · Group 2

## Abstract

We reproduce the method of Liu (2021), *Identifying urban land use social functional units: a case study using OSM data* (International Journal of Digital Earth 14(12), 1798–1817, doi:[10.1080/17538947.2021.1988161](https://doi.org/10.1080/17538947.2021.1988161)). The paper clusters OpenStreetMap building polygons with a polygon-aware DBSCAN and merges each cluster into a "functional unit". For residential buildings in Beijing it reports a search radius Eps of 106 m and 110 clusters.

We apply the same workflow to residential buildings in the district of Lend, Graz. With the paper's tag-based selection, only 33 % of Lend's buildings are tagged as residential and 45 % carry only `building=yes`. The paper's Eps rule chooses 38 m, which gives 31 clusters, about 13 % noise and a median of 11 buildings per cluster. The method can be reproduced, but buildings tagged only `building=yes` are left out, so the result depends on OSM tagging completeness. The Eps rule ("fewest noise") always picks the largest candidate, and cluster counts cannot be compared with Beijing; only Eps can.

## Repository structure

```
GIS-Midterm-GR2/
├── residential_dbscan_lend.py   # main marimo notebook: full workflow, all figures
├── src/                         # helper code 
├── data/                        # cached OSM downloads (parquet), created on first run
│   ├── lend_gebaeude.parquet    #   buildings
│   └── lend_grenze.parquet      #   district boundary
├── figures/                     # output figures 01–06 (written by the notebook)
├── pyproject.toml               # dependencies (managed with uv)
├── uv.lock                      # exact package versions
└── README.md
```

File names in `data/` are German (`gebaeude` = buildings, `grenze` = boundary) on purpose, so that the cached files from our first download keep being found.

## Hardware and environment

- Tested on: macOS (Apple Silicon), 16 GB RAM; Windows 10 Pro, Lenovo ThinkPad T460p, 32 GB RAM ; Windows 11 Home, Acer Spin SP314-54N, 8 GB RAM*(TODO group: add the machines each member used, e.g. Windows laptop)*.
- Python 3.14, managed by [uv](https://docs.astral.sh/uv/).
- Main packages: marimo, geopandas, osmnx, numpy, pandas, matplotlib, contextily (see `pyproject.toml` for versions).
- Internet is needed only on the first run (OSM download) and for the grey basemap tiles. Without internet, set `BASEMAP = False`; the analysis itself then runs offline from `data/`.
- Runtime: a few seconds with cached data. The first OSM download takes about 1 minute.

## Setup

```bash
git clone https://github.com/Hannahoet/GIS-Midterm-GR2.git
cd GIS-Midterm-GR2
uv sync
```

`uv sync` creates a `.venv` folder with exactly the package versions from `uv.lock`. If Python 3.14 is missing: `uv python install 3.14`.

## How to run

Interactive (edit and explore):

```bash
uv run marimo edit residential_dbscan_lend.py
```

As an app (read-only, runs all cells):

```bash
uv run marimo run residential_dbscan_lend.py
```

All settings are in the first settings cell of the notebook:

| Setting | Default | Meaning |
|---|---|---|
| `PLACES` | `{"Lend": "Lend, Graz, Austria"}` | study area(s), name → OSM search term |
| `MIN_POLYS` | `4` | minimum neighbours incl. the building itself (as in the paper) |
| `EPS` | `None` | search radius in m; `None` = automatic (paper rule) |
| `POLY_DEGREE` | `6` | degree of the polynomial fitted to the k-distance curve |
| `BUFFER_M` | `20` | buffer in m used to merge a cluster into a functional unit |
| `BASEMAP` | `True` | grey Esri basemap behind the maps (needs contextily + internet) |

**Note on reproducibility:** the notebook downloads OSM only if `data/*.parquet` does not exist. To get exactly our results, use the cached files from this repository. Deleting `data/` downloads the current OSM state, and the numbers will change.

## Method in short

1. Load all building polygons of the district with `osmnx`, project to UTM 33N (EPSG:32633), keep only buildings whose centroid lies inside the district boundary.
2. Select residential buildings by their `building=*` tag (`residential, apartments, house, detached, terrace, semidetached_house, dormitory, bungalow`).
3. k-distance curve: for each building, the radius from its centroid that touches its 4 nearest polygons (incl. itself).
4. Fit a polynomial (degree 6) to the sorted curve; its inflection points are the Eps candidates.
5. Paper rule: choose the candidate with the lowest noise share.
6. Polygon DBSCAN: a building is a neighbour if its polygon lies within Eps of the centroid. Core buildings are defined as in the paper; cluster expansion uses a symmetric neighbourhood (see deviations).
7. Functional units: merge each cluster's buildings and close the gaps with a ±20 m buffer.

## Deviations from the paper

- **Study area and classes:** only residential buildings in one district of Graz instead of three classes for Beijing.
- **Symmetric expansion:** the paper's centroid-to-polygon neighbourhood is not symmetric (A can reach B while B cannot reach A). This produced clusters with 1–3 buildings. We keep the paper's core-point definition but expand clusters in both directions. A few small clusters remain because of the order in which border buildings are assigned.
- **Functional units:** ±20 m buffer closing instead of the paper's construction; the buffer is fixed and does not depend on Eps.
- The paper publishes no code, and its appendix link is a placeholder ("XXX"). The polynomial degree is not reported, so we chose 6.

## Results (Lend, OSM download 2026-12-13)

| | Beijing (paper) | Lend (ours) |
|---|---|---|
| Eps | 106 m | 38 m |
| Clusters | 110 | 31 |
| Noise | n/a | ≈13 % |
| Median buildings per cluster | n/a | 11 |

Eps candidates: 17, 23, 30 and 38 m.

## Figures

| File | Content |
|---|---|
| `figures/01_tags.png` | share of buildings tagged residential, only `building=yes`, other |
| `figures/02_k_distance.png` | k-distance curve, polynomial fit and chosen Eps |
| `figures/03_clusters.png` | residential clusters on a basemap (colour = cluster size, grey = noise) |
| `figures/04_functional_units.png` | functional units (buffered clusters) |
| `figures/05_noise_share.png` | sensitivity of noise share to Eps from 5 to 200 m |
| `figures/06_number_of_clusters.png` | sensitivity of the number of clusters to Eps from 5 to 200 m |
| `figures/07_cluster_sizes.png` | cumulative distribution of cluster sizes |

## Data provenance and licences

- **Buildings and district boundary:** © OpenStreetMap contributors, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/). Downloaded 2026-12-13 with osmnx (Overpass API / Nominatim). Vector data; positional accuracy depends on individual mappers.
- **Basemap:** Esri World Gray Canvas via contextily, display only, © Esri. Not used in the analysis.
- **Known biases:** buildings tagged only `building=yes` (45 % in Lend) are excluded from the residential selection, so residential areas are under-represented; untagged garages and sheds count as buildings, and buildings near the district boundary lose neighbours on the other side (edge effect).

## Team

All members contributed equally to the paper research, the report and the presentation.

| Member | Additional contribution |
|---|---|
| Hannah | Code: basic structure of the analysis and later improvements, package definition |
| Felix | Code: Project setup with uv; code improvements (especially visualisations); README  |
| Antonia |  |
| Nicole | Code: code improvements on visualisations; adjustments README|

## AI use

Tools used: Claude, Perplexity​

How we used AI:​

Code improvement: AI suggestions helped us refine and simplify our Python code, including structure and readability.

Parameter search: AI helped us find suitable parameters for the method (e.g. Eps, polynomial degree, buffer size).​

## Reference

Liu, Z. (2021). Identifying urban land use social functional units: a case study using OSM data. *International Journal of Digital Earth*, 14(12), 1798–1817. https://doi.org/10.1080/17538947.2021.1988161
