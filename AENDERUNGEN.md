# What changed in `wohnen_dbscan_vergleich.py` and why

## Before you run it
- Put the file next to your old notebook and run `uv add matplotlib` (osmnx does not install it). scipy is no longer needed.
- Then run `uv run marimo edit wohnen_dbscan_vergleich.py`.
- The first run downloads OSM for Lend **and** Andritz (Andritz is ~5x bigger, so expect a few minutes). After that, everything loads from `data/`.
- **Status:** I tested it only on fake buildings, because my sandbox can't reach OpenStreetMap. It runs without errors, but the real numbers come from your first run.

## 1. Fixes and improvements to the method
| What | Old | New | Why |
|---|---|---|---|
| Data | downloaded only residential tags | downloads **all** buildings once, keeps the `building` tag, and filters in pandas | Lets us count `building=yes` (our go/no-go check) without a second download |
| Saving data | none, re-downloaded from OSM every run | saved to `data/<bezirk>_gebaeude.gpkg` with the download date | OSM changes daily. Without a saved file, two people in the group get different results. That is the "reproducible" in the course title |
| k-distance | bisection (12 guesses per building) with a circle drawn as a 32-corner polygon | sorts the **exact distances** centroid → building and takes the 4th smallest | Same idea, but exact and easier to explain. A circle around the centroid touches a building **exactly when** distance ≤ radius. Old and new differed by at most 1.4 m on test data |
| DBSCAN neighbours | `buffer(eps)` + `intersects` per building | one `sindex.query(..., predicate="dwithin", distance=eps)` for all buildings | Same rule, exact circle, and faster (needed for the sensitivity plot and the slider) |
| scipy `cKDTree` | used | removed | No longer needed |
| DBSCAN algorithm, Eps rule, MinPolys, buffer | unchanged | unchanged | We are reproducing the paper |

## 2. Second Bezirk: Andritz
Lend is dense and inner-city. Andritz is a suburban edge district with many single-family houses. If the paper's rules work, they should give Andritz a clearly **larger** Eps. If they don't, that is a finding for the report. To change the Bezirk, edit `PLACES` in the settings cell (e.g. `"St. Peter, Graz, Austria"`).

## 3. Figures (saved in `figures/`)
1. **01_tags**: share of buildings tagged residential, only `building=yes`, or another type. This shows how much data the method never sees.
2. **02_k_distanz**: both k-distance curves on one plot, with the chosen Eps per Bezirk.
3. **03_sensitivitaet**: noise % and number of clusters for Eps from 5 to 200 m, with the candidates and the chosen value. This shows the weak point in the paper (next section).
4. **04_karten**: maps side by side. Buildings are coloured by **cluster size** instead of random colours, noise is grey, functional units are outlined, and the Bezirk boundary is dashed. Both maps share the same colour scale.
5. **05_clustergroessen**: distribution of cluster sizes (cumulative, log scale).
6. **Comparison table** (in the notebook): Eps, cluster count, noise %, median cluster size, % of the Bezirk covered by functional units.
7. **Interactive** (notebook only): choose a Bezirk and drag an Eps slider to see the map update.

## 4. Things to say in the report (weaknesses, not bugs)
- **The Eps rule is circular.** Noise can only fall as Eps grows, so "the candidate with the least noise" is always the **largest** candidate. We kept the rule because we are reproducing the paper, and figure 3 shows the effect.
- **`building=yes` is dropped.** Every building tagged only `yes` is invisible to the method. Report the % from figure 1. If it is large, check whether residential `landuse` polygons could rescue those buildings. That is a possible extension, not something the paper does.
- **Functional units:** we use `buffer(20).buffer(-20)` (closing). Check in the paper whether Liu uses convex hulls instead. If they do, `.convex_hull` is a one-line swap, but you should say which one we chose and why.
- **MinPolys counts the building itself** (as sklearn's DBSCAN does). The paper doesn't say clearly, so mention it.
- Validation stays qualitative (as in the paper). An easy upgrade: compare against the Graz Flächenwidmungsplan.

## AI-use note for the appendix
Claude reviewed the group's code, rewrote the k-distance and neighbour search to use exact distances, added data caching, a second Bezirk, and figures 1, 3, 4 (colouring), 5 and the slider. The method choices (paper rules) were kept by the group.
