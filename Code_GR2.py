import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import geopandas as gpd
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import osmnx as ox
    from scipy.spatial import cKDTree

    return Path, cKDTree, mo, np, ox, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Wohnen in Lend: Polygon-DBSCAN

    Nachbau der Methode aus *Identifying urban land use social functional units:
    a case study using OSM data* (IJDE 2021).

    **Ablauf:** Wohngebäude aus OSM laden → Suchradius Eps schätzen →
    Gebäude clustern → Cluster zu Funktionseinheiten zusammenfassen → Figure
    """)
    return


@app.cell
def _():
    # ---- Einstellungen: hier kann man alles ändern ----
    PLACE = "Lend, Graz, Austria"  # Untersuchungsgebiet
    MIN_POLYS = 4                  # Mindestanzahl Gebäude in der Nachbarschaft (Paper: 4)
    EPS = None                     # Suchradius in m, None = automatisch (Paper-Regel)
    POLY_DEGREE = 6                # Grad des Polynoms für die k-Distanz-Kurve
    BUFFER_M = 20                  # Puffer in m für die Funktionseinheiten
    CRS_M = 32633                  # metrisches Koordinatensystem (UTM 33N)

    # Welche OSM-Gebäudetypen zählen als "Wohnen"
    RES_BUILDING = [
        "residential", "apartments", "house", "detached", "terrace",
        "semidetached_house", "dormitory", "bungalow",
    ]
    return BUFFER_M, CRS_M, EPS, MIN_POLYS, PLACE, POLY_DEGREE, RES_BUILDING


@app.cell
def _(cKDTree, np):
    def k_distances(gdf, min_polys):
        """Für jedes Gebäude: kleinster Radius, in dem min_polys Gebäude liegen."""
        tree = gdf.sindex
        cents = gdf.geometry.centroid
        xy = np.c_[cents.x, cents.y]
        # Obergrenze für die Suche: Abstand zum min_polys-ten nächsten Gebäude
        k = min(min_polys, len(gdf))
        upper = cKDTree(xy).query(xy, k=[k])[0][:, 0]

        radii = []
        for c, hi in zip(cents, upper):
            lo, hi = 0.0, max(hi, 1.0)
            for _ in range(12):  # Bisektion: Radius immer weiter eingrenzen
                mid = (lo + hi) / 2
                n = len(tree.query(c.buffer(mid, resolution=8), predicate="intersects"))
                lo, hi = (mid, hi) if n < min_polys else (lo, mid)
            radii.append(hi)
        return np.sort(radii)

    def eps_candidates(E, degree):
        """Eps-Kandidaten = Wendepunkte der gefitteten k-Distanz-Kurve."""
        x = np.linspace(0, 1, len(E))
        coef = np.polyfit(x, E, degree)
        roots = np.roots(np.polyder(coef, 2))  # 2. Ableitung = 0
        roots = roots[np.isreal(roots)].real
        roots = roots[(roots > 0) & (roots < 1)]
        candidates = [float(v) for v in np.polyval(coef, roots) if v > 1]
        return x, np.polyval(coef, x), sorted(candidates)

    def polygon_dbscan(gdf, eps, min_polys):
        """DBSCAN für Polygone. Ergebnis: Clusternummer pro Gebäude, -1 = Noise."""
        tree = gdf.sindex
        cents = gdf.geometry.centroid.values
        # Nachbarn eines Gebäudes = alle Gebäude, die den Kreis (Radius eps) berühren
        neighbors = [tree.query(c.buffer(eps, resolution=8), predicate="intersects") for c in cents]
        is_core = np.array([len(n) >= min_polys for n in neighbors])

        labels = np.full(len(gdf), -1)
        cluster_id = 0
        for start in range(len(gdf)):
            if labels[start] != -1 or not is_core[start]:
                continue
            labels[start] = cluster_id
            todo = [start]
            while todo:
                i = todo.pop()
                if not is_core[i]:  # Randgebäude werden nicht weiter ausgedehnt
                    continue
                for j in neighbors[i]:
                    if labels[j] == -1:
                        labels[j] = cluster_id
                        todo.append(j)
            cluster_id += 1
        return labels

    return eps_candidates, k_distances, polygon_dbscan


@app.cell
def _(CRS_M, PLACE, RES_BUILDING, mo, ox):
    res = ox.features_from_place(PLACE, tags={"building": RES_BUILDING})
    res = res[res.geometry.type.isin(["Polygon", "MultiPolygon"])]
    res = res[["geometry"]].reset_index(drop=True).to_crs(CRS_M)
    res = res[res.geometry.is_valid & ~res.geometry.is_empty].reset_index(drop=True)

    mo.md(f"**{len(res)}** Wohngebäude in {PLACE}")
    return (res,)


@app.cell
def _(
    EPS,
    MIN_POLYS,
    POLY_DEGREE,
    eps_candidates,
    k_distances,
    mo,
    np,
    polygon_dbscan,
    res,
):
    E = k_distances(res, MIN_POLYS)
    x, fit, candidates = eps_candidates(E, POLY_DEGREE)

    if EPS is not None:
        eps = EPS
    else:
        # Paper-Regel: der Kandidat, bei dem am wenigsten Gebäude als Noise übrig bleiben
        candidates = candidates or [float(np.percentile(E, 90))]
        eps = min(candidates, key=lambda e: (polygon_dbscan(res, e, MIN_POLYS) == -1).sum())

    mo.md(f"**Eps = {eps:.0f} m** (Kandidaten: {[round(c) for c in candidates]})")
    return E, eps, fit, x


@app.cell
def _(BUFFER_M, MIN_POLYS, eps, mo, polygon_dbscan, res):
    labels = polygon_dbscan(res, eps, MIN_POLYS)
    n_clusters = int(labels.max() + 1)

    # Funktionseinheit = alle Gebäude eines Clusters zusammenfassen und mit Puffer umhüllen
    _g = res.assign(cluster=labels)
    _g = _g[_g["cluster"] >= 0].dissolve(by="cluster")
    units = _g.geometry.buffer(BUFFER_M).buffer(-BUFFER_M)

    _noise = (labels == -1).sum()
    mo.md(f"**{n_clusters} Cluster**, {_noise} Noise-Gebäude ({100 * _noise / len(labels):.1f} %)")
    return labels, n_clusters, units


@app.cell
def _(
    E,
    MIN_POLYS,
    Path,
    eps,
    fit,
    labels,
    n_clusters,
    np,
    plt,
    res,
    units,
    x,
):
    _fig, _ax = plt.subplots(1, 3, figsize=(18, 6))

    # 1) k-Distanz-Kurve mit gewähltem Eps
    _ax[0].scatter(x, E, s=3, c="red", label="k-Distanz")
    _ax[0].plot(x, fit, c="blue", label="Polynom-Fit")
    _ax[0].axhline(eps, c="green", ls="--", label=f"gewählt: {eps:.0f} m")
    _ax[0].set(title=f"k-Distanz (MinPolys={MIN_POLYS})", xlabel="sortierter Index", ylabel="Eps [m]")
    _ax[0].legend()

    # 2) Cluster (zufällige Farben, Noise = schwarz)
    _colors = np.random.default_rng(1).random(max(n_clusters, 1))
    _in = labels >= 0
    res[_in].assign(farbe=_colors[labels[_in]]).plot(column="farbe", cmap="turbo", ax=_ax[1])
    res[~_in].plot(ax=_ax[1], color="black")
    _ax[1].set_title(f"Cluster Wohnen (Eps={eps:.0f} m, {n_clusters} Cluster)")

    # 3) Funktionseinheiten
    res.plot(ax=_ax[2], color="lightgrey")
    units.plot(ax=_ax[2], facecolor="none", edgecolor="crimson", linewidth=1)
    _ax[2].set_title("Funktionseinheiten Wohnen")

    _ax[1].set_axis_off()
    _ax[2].set_axis_off()
    _fig.tight_layout()

    Path("figures").mkdir(exist_ok=True)
    _fig.savefig("figures/lend_wohnen.png", dpi=200)
    _fig
    return


if __name__ == "__main__":
    app.run()
