import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from datetime import date
    from pathlib import Path

    import geopandas as gpd
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import osmnx as ox
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    return (
        LinearSegmentedColormap,
        LogNorm,
        Path,
        date,
        gpd,
        mo,
        np,
        ox,
        pd,
        plt,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Wohnen in Graz: Polygon-DBSCAN, Lend vs. Andritz

    Nachbau der Methode aus *Identifying urban land use social functional units:
    a case study using OSM data* (IJDE 2021).

    **Ablauf:** Gebäude aus OSM laden (und lokal speichern) → wie viele sind als Wohnen
    erkennbar? → Suchradius Eps schätzen → Gebäude clustern → Cluster zu
    Funktionseinheiten zusammenfassen → Bezirke vergleichen.
    """)
    return


@app.cell
def _(Path):
    # ---- Einstellungen: hier kann man alles ändern ----
    PLACES = {  # Untersuchungsgebiete: Kurzname -> Suchbegriff für OSM
        "Lend": "Lend, Graz, Austria",
        "Andritz": "Andritz, Graz, Austria",
    }
    MIN_POLYS = 4        # Mindestanzahl Gebäude in der Nachbarschaft, inkl. dem Gebäude selbst (Paper: 4)
    EPS = None           # Suchradius in m, None = automatisch 
    POLY_DEGREE = 6      # Grad des Polynoms für die k-Distanz-Kurve
    BUFFER_M = 20        # Puffer in m für die Funktionseinheiten
    CRS_M = 32633        # Koordinatensystem (UTM 33N)
    DATA_DIR = Path("data")      # hier werden die OSM-Downloads gespeichert
    FIG_DIR = Path("figures")    # hier landen die Bilder

    # Welche OSM-Gebäudetypen zählen als "Wohnen"
    RES_BUILDING = [
        "residential", "apartments", "house", "detached", "terrace",
        "semidetached_house", "dormitory", "bungalow",
    ]

    # Eine feste Farbe pro Bezirk, in allen Grafiken gleich
    FARBE = dict(zip(PLACES, ["#257de0", "#f47230", "#00b894", "#8e44ad"]))
    return (
        BUFFER_M,
        CRS_M,
        DATA_DIR,
        EPS,
        FARBE,
        FIG_DIR,
        MIN_POLYS,
        PLACES,
        POLY_DEGREE,
        RES_BUILDING,
    )


@app.cell
def _(CRS_M, DATA_DIR, date, gpd, np, ox):
    def load_buildings(name, place):
        """Alle Gebäude eines Bezirks laden. Beim ersten Mal von OSM, danach aus der Datei.
        So rechnen alle in der Gruppe mit denselben Daten (OSM ändert sich ständig)."""
        datei = DATA_DIR / f"{name.lower()}_gebaeude.parquet"
        if datei.exists():
            return gpd.read_parquet(datei)
        DATA_DIR.mkdir(exist_ok=True)
        gdf = ox.features_from_place(place, tags={"building": True})
        gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
        gdf = gdf[["building", "geometry"]].reset_index(drop=True).to_crs(CRS_M)
        gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].reset_index(drop=True)
        gdf["abruf"] = date.today().isoformat()  # Datum des Downloads merken
        gdf.to_parquet(datei)
        return gdf

    def load_boundary(name, place):
        """Bezirksgrenze laden (auch lokal gespeichert)."""
        datei = DATA_DIR / f"{name.lower()}_grenze.parquet"
        if datei.exists():
            return gpd.read_parquet(datei)
        DATA_DIR.mkdir(exist_ok=True)
        grenze = ox.geocode_to_gdf(place)[["geometry"]].to_crs(CRS_M)
        grenze.to_parquet(datei)
        return grenze

    def k_distances(gdf, min_polys, max_dist=1000):
        """Für jedes Gebäude: kleinster Radius um den Schwerpunkt, in dem min_polys Gebäude liegen.

        Ein Kreis um den Schwerpunkt berührt ein Gebäude genau dann, wenn der
        Abstand Schwerpunkt -> Gebäude <= Radius ist. Darum reicht es, die
        Abstände zu sortieren: der min_polys-kleinste Abstand ist der Radius.
        (Das Gebäude selbst hat Abstand 0 und zählt mit.)
        """
        radii = []
        for c in gdf.geometry.centroid:
            # nur Gebäude im Umkreis von max_dist anschauen (schneller)
            nah = gdf.sindex.query(c, predicate="dwithin", distance=max_dist)
            d = np.sort(gdf.geometry.iloc[nah].distance(c).to_numpy())
            # wer weniger als min_polys Nachbarn hat, ist sowieso Noise
            radii.append(d[min_polys - 1] if len(d) >= min_polys else max_dist)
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
        # Nachbarn = alle Gebäude mit Abstand <= eps zum Schwerpunkt
        # (= alle Gebäude, die den Kreis mit Radius eps berühren)
        i, j = gdf.sindex.query(gdf.geometry.centroid, predicate="dwithin", distance=eps)
        neighbors = [[] for _ in range(len(gdf))]
        for a, b in zip(i, j):
            neighbors[a].append(b)
        is_core = np.array([len(n) >= min_polys for n in neighbors])

        labels = np.full(len(gdf), -1)
        cluster_id = 0
        for start in range(len(gdf)):
            if labels[start] != -1 or not is_core[start]:
                continue
            labels[start] = cluster_id
            todo = [start]
            while todo:
                k = todo.pop()
                if not is_core[k]:  # Randgebäude werden nicht weiter ausgedehnt
                    continue
                for n in neighbors[k]:
                    if labels[n] == -1:
                        labels[n] = cluster_id
                        todo.append(n)
            cluster_id += 1
        return labels

    def make_units(gdf, labels, buffer_m):
        """Funktionseinheit = alle Gebäude eines Clusters zusammenfassen und mit Puffer umhüllen."""
        g = gdf.assign(cluster=labels)
        g = g[g["cluster"] >= 0].dissolve(by="cluster")
        return g.geometry.buffer(buffer_m).buffer(-buffer_m)

    def noise_share(labels):
        """Anteil Noise-Gebäude in Prozent."""
        return 100 * (labels == -1).mean()

    def cluster_sizes(labels):
        """Anzahl Gebäude pro Cluster."""
        return np.bincount(labels[labels >= 0], minlength=1)

    return (
        cluster_sizes,
        eps_candidates,
        k_distances,
        load_boundary,
        load_buildings,
        make_units,
        noise_share,
        polygon_dbscan,
    )


@app.cell
def _(PLACES, load_boundary, load_buildings):
    # Daten laden (beim ersten Mal dauert das, danach kommt alles aus data/)
    gebaeude = {name: load_buildings(name, place) for name, place in PLACES.items()}
    grenzen = {name: load_boundary(name, place) for name, place in PLACES.items()}
    return gebaeude, grenzen


@app.cell
def _(RES_BUILDING, gebaeude, mo, pd):
    # Wie viele Gebäude sind überhaupt als Wohnen erkennbar?
    # Gebäude mit nur building=yes fallen beim Wohn-Filter raus.
    def _art(tag):
        if tag in RES_BUILDING:
            return "Wohnen (getaggt)"
        if tag == "yes":
            return "nur building=yes"
        return "anderer Typ"

    _spalten = ["Wohnen (getaggt)", "nur building=yes", "anderer Typ"]
    tag_tabelle = pd.DataFrame(
        {name: gdf["building"].map(_art).value_counts() for name, gdf in gebaeude.items()}
    ).T.reindex(columns=_spalten).fillna(0).astype(int)
    tag_prozent = (100 * tag_tabelle.div(tag_tabelle.sum(axis=1), axis=0)).round(1)

    _abruf = {name: gdf["abruf"].iloc[0] for name, gdf in gebaeude.items()}
    mo.vstack([
        mo.md(f"### Gebäude-Tags (OSM-Abruf: {_abruf})"),
        mo.md("Anzahl:"), tag_tabelle,
        mo.md("Anteil in %:"), tag_prozent,
    ])
    return (tag_prozent,)


@app.cell
def _(FIG_DIR, plt, tag_prozent):
    # Abbildung 1: Welcher Anteil der Gebäude ist überhaupt als Wohnen erkennbar?
    _farben = {"Wohnen (getaggt)": "#00b894", "nur building=yes": "#f2a600", "anderer Typ": "#c8c8c8"}
    _fig, _ax = plt.subplots(figsize=(9, 2.6))
    _left = [0] * len(tag_prozent)
    for _spalte, _farbe in _farben.items():
        _werte = tag_prozent[_spalte]
        _ax.barh(tag_prozent.index, _werte, left=_left, color=_farbe,
                 edgecolor="white", linewidth=2, label=_spalte)
        for _y, (_l, _w) in enumerate(zip(_left, _werte)):
            if _w >= 6:  # nur beschriften, wenn der Balken breit genug ist
                _ax.text(_l + _w / 2, _y, f"{_w:.0f} %", ha="center", va="center", fontsize=9)
        _left = [a + b for a, b in zip(_left, _werte)]
    _ax.set(xlim=(0, 100), xlabel="Anteil aller Gebäude [%]",
            title="Wie viele Gebäude sind als Wohnen getaggt?")
    _ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False)
    _ax.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    _fig.savefig(FIG_DIR / "01_tags.png", dpi=200)
    _fig
    return


@app.cell
def _(
    BUFFER_M,
    EPS,
    MIN_POLYS,
    POLY_DEGREE,
    RES_BUILDING,
    eps_candidates,
    gebaeude,
    k_distances,
    make_units,
    noise_share,
    np,
    polygon_dbscan,
):
    # Die ganze Analyse, einmal pro Bezirk
    ergebnis = {}
    for _name, _gdf in gebaeude.items():
        _res = _gdf[_gdf["building"].isin(RES_BUILDING)].reset_index(drop=True)
        _E = k_distances(_res, MIN_POLYS)
        _x, _fit, _cands = eps_candidates(_E, POLY_DEGREE)
        _cands = _cands or [float(np.percentile(_E, 90))]  # falls kein Wendepunkt gefunden

        if EPS is not None:
            _eps = EPS
        else:
            # Paper-Regel: der Kandidat, bei dem am wenigsten Gebäude als Noise übrig bleiben
            _eps = min(_cands, key=lambda e: noise_share(polygon_dbscan(_res, e, MIN_POLYS)))

        _labels = polygon_dbscan(_res, _eps, MIN_POLYS)
        ergebnis[_name] = dict(res=_res, E=_E, x=_x, fit=_fit, candidates=_cands, eps=_eps,
                               labels=_labels, units=make_units(_res, _labels, BUFFER_M))
    return (ergebnis,)


@app.cell
def _(cluster_sizes, ergebnis, grenzen, mo, noise_share, np, pd, tag_prozent):
    # Vergleichstabelle: die wichtigsten Kennzahlen pro Bezirk
    _zeilen = {}
    for _name, _r in ergebnis.items():
        _lab = _r["labels"]
        _groessen = cluster_sizes(_lab)
        _flaeche = grenzen[_name].area.sum() / 1e6  # km²
        _anteil = 100 * _r["units"].union_all().area / 1e6 / _flaeche if len(_r["units"]) else 0.0
        _zeilen[_name] = {
            "Fläche Bezirk [km²]": round(_flaeche, 2),
            "Wohngebäude (getaggt)": len(_lab),
            "Wohngebäude pro km²": round(len(_lab) / _flaeche),
            "nur building=yes [%]": float(tag_prozent.loc[_name, "nur building=yes"]),
            "Eps-Kandidaten [m]": ", ".join(str(round(c)) for c in _r["candidates"]),
            "Eps gewählt [m]": round(_r["eps"]),
            "Cluster": int(_lab.max() + 1),
            "Noise [%]": round(noise_share(_lab), 1),
            "Median Gebäude/Cluster": int(np.median(_groessen)),
            "größter Cluster (Gebäude)": int(_groessen.max()),
            "Funktionseinheiten [% der Bezirksfläche]": round(_anteil, 1),
        }
    _vergleich = pd.DataFrame(_zeilen)
    mo.vstack([mo.md("### Vergleich der Bezirke"), _vergleich])
    return


@app.cell
def _(
    FARBE,
    FIG_DIR,
    LinearSegmentedColormap,
    LogNorm,
    MIN_POLYS,
    cluster_sizes,
    ergebnis,
    grenzen,
    plt,
):
    # Abbildung 2: Nachbau der Paper-Figures, eine Zeile pro Bezirk
    # Spalten: k-Distanz-Kurve | Cluster | Funktionseinheiten
    _n = len(ergebnis)
    _fig, _ax = plt.subplots(_n, 3, figsize=(18, 6 * _n), squeeze=False, layout="constrained")

    # gleiche Farbskala für alle Bezirke: größter Cluster aus allen
    _vmax = max(max(cluster_sizes(r["labels"]).max(), MIN_POLYS + 1) for r in ergebnis.values())
    _norm = LogNorm(vmin=MIN_POLYS, vmax=_vmax)
    _blau = LinearSegmentedColormap.from_list("blau", ["#84b9f3", "#0e3d7e"])

    for _row, (_name, _r) in zip(_ax, ergebnis.items()):
        _res, _lab = _r["res"], _r["labels"]
        _in = _lab >= 0
        _size = cluster_sizes(_lab)
        _n_cl = int(_lab.max() + 1)

        # 1) k-Distanz-Kurve mit gewähltem Eps
        _row[0].scatter(_r["x"], _r["E"], s=3, color=FARBE[_name], alpha=0.5, label="k-Distanz")
        _row[0].plot(_r["x"], _r["fit"], c="black", lw=1.5, label="Polynom-Fit")
        _row[0].axhline(_r["eps"], c="green", ls="--", label=f"gewählt: {_r['eps']:.0f} m")
        _row[0].set(title=f"{_name}: k-Distanz (MinPolys={MIN_POLYS})",
                    xlabel="sortierter Index", ylabel="Eps [m]")
        _row[0].legend()

        # 2) Cluster: je dunkler, desto mehr Gebäude im Cluster (Noise = grau)
        grenzen[_name].boundary.plot(ax=_row[1], color="#666666", lw=1, ls="--")
        _res[~_in].plot(ax=_row[1], color="#c8c8c8", edgecolor="face", linewidth=0.4)
        if _in.any():
            _res[_in].assign(n=_size[_lab[_in]]).plot(
                ax=_row[1], column="n", cmap=_blau, norm=_norm, edgecolor="face", linewidth=0.4)
        _row[1].set_title(f"{_name}: Cluster (Eps={_r['eps']:.0f} m, {_n_cl} Cluster)")

        # 3) Funktionseinheiten
        grenzen[_name].boundary.plot(ax=_row[2], color="#666666", lw=1, ls="--")
        _res.plot(ax=_row[2], color="lightgrey")
        _r["units"].plot(ax=_row[2], facecolor="none", edgecolor="crimson", linewidth=1)
        _row[2].set_title(f"{_name}: Funktionseinheiten")

        _row[1].set_axis_off()
        _row[2].set_axis_off()

    _fig.colorbar(plt.cm.ScalarMappable(norm=_norm, cmap=_blau), ax=_ax[:, 1].tolist(),
                  shrink=0.5, label="Gebäude im Cluster (log. Skala)")
    FIG_DIR.mkdir(exist_ok=True)
    _fig.savefig(FIG_DIR / "02_nachbau.png", dpi=200)
    _fig
    return


@app.cell
def _(
    FARBE,
    FIG_DIR,
    MIN_POLYS,
    ergebnis,
    noise_share,
    np,
    plt,
    polygon_dbscan,
):
    # Abbildung 3: Wie stark hängt das Ergebnis von Eps ab?
    # (dauert etwas, weil DBSCAN für jeden Wert neu läuft)
    _eps_test = np.arange(5, 205, 5)
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for _name, _r in ergebnis.items():
        _c = FARBE[_name]
        _labs = [polygon_dbscan(_r["res"], _e, MIN_POLYS) for _e in _eps_test]
        _ax[0].plot(_eps_test, [noise_share(_l) for _l in _labs], color=_c, lw=2, label=_name)
        _ax[1].plot(_eps_test, [_l.max() + 1 for _l in _labs], color=_c, lw=2, label=_name)
        for _e in _r["candidates"]:  # Kandidaten (Wendepunkte) als Punkte
            _l = polygon_dbscan(_r["res"], _e, MIN_POLYS)
            _ax[0].scatter(_e, noise_share(_l), color=_c, s=30, zorder=3)
            _ax[1].scatter(_e, _l.max() + 1, color=_c, s=30, zorder=3)
        # gewählter Wert als großer Ring
        _l = _r["labels"]
        _ax[0].scatter(_r["eps"], noise_share(_l), s=140, facecolor="none", edgecolor="#191919", lw=1.5, zorder=4)
        _ax[1].scatter(_r["eps"], _l.max() + 1, s=140, facecolor="none", edgecolor="#191919", lw=1.5, zorder=4)
    _ax[0].set(title="Noise-Anteil sinkt, je größer Eps", xlabel="Eps [m]", ylabel="Noise-Gebäude [%]")
    _ax[1].set(title="Anzahl Cluster", xlabel="Eps [m]", ylabel="Cluster")
    for _a in _ax:
        _a.grid(alpha=0.3)
        _a.spines[["top", "right"]].set_visible(False)
        _a.legend(frameon=False)
    _fig.text(0.5, -0.02, "Punkte = Eps-Kandidaten (Wendepunkte), Ring = nach Paper-Regel gewählt",
              ha="center", fontsize=9, color="#666666")
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "03_sensitivitaet.png", dpi=200, bbox_inches="tight")
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Schwäche der Paper-Regel:** Der Noise-Anteil kann mit größerem Eps nur gleich
    bleiben oder sinken (ein größerer Kreis enthält immer mindestens so viele
    Nachbarn). Die Regel "Kandidat mit dem wenigsten Noise" wählt darum immer den
    größten Kandidaten.
    """)
    return


@app.cell
def _(FARBE, FIG_DIR, cluster_sizes, ergebnis, np, plt):
    # Abbildung 4: Wie groß sind die Cluster? (kumulierte Verteilung)
    _fig, _ax = plt.subplots(figsize=(8, 4.5))
    for _name, _r in ergebnis.items():
        _lab = _r["labels"]
        if not (_lab >= 0).any():
            continue
        _g = np.sort(cluster_sizes(_lab))
        _anteil = np.arange(1, len(_g) + 1) / len(_g) * 100
        _ax.step(_g, _anteil, where="post", color=FARBE[_name], lw=2,
                 label=f"{_name} (Median {np.median(_g):.0f})")
    _ax.set(xscale="log", xlabel="Gebäude pro Cluster (log)",
            ylabel="Anteil der Cluster [%]",
            title="Clustergrößen: Anteil der Cluster mit höchstens x Gebäuden")
    _ax.grid(alpha=0.3)
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(frameon=False)
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "04_clustergroessen.png", dpi=200)
    _fig
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
