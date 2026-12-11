import marimo

__generated_with = "0.26.1"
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
    return LinearSegmentedColormap, LogNorm, Path, date, gpd, mo, np, ox, pd, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Wohnen in Graz: Polygon-DBSCAN, Lend vs. Andritz

    Nachbau der Methode aus *Identifying urban land use social functional units:
    a case study using OSM data* (Liu 2021, IJDE 14:12).

    **Ablauf:** Gebäude aus OSM laden (und lokal speichern) → wie viele sind nur
    `building=yes`? → Suchradius Eps schätzen → Gebäude clustern → Cluster zu
    Funktionseinheiten zusammenfassen → zwei Bezirke vergleichen.

    **Warum Andritz?** Lend ist dicht, innenstadtnah, mit Blockrandbebauung.
    Andritz ist ein Randbezirk mit vielen Einfamilienhäusern und Freiflächen.
    Wenn die Methode funktioniert, sollte sie dort ein größeres Eps und
    andere Cluster liefern. Das ist der Test, ob die Paper-Regeln auf eine
    andere Siedlungsstruktur übertragbar sind.
    """)
    return


@app.cell
def _(Path):
    # ---- Einstellungen: hier kann man alles ändern ----
    PLACES = {  # Untersuchungsgebiete: Kurzname -> Suchbegriff für OSM
        "Lend": "Lend, Graz, Austria",
        "Andritz": "Andritz, Graz, Austria",
    }
    MIN_POLYS = 4        # Mindestanzahl Gebäude in der Nachbarschaft, inkl. Gebäude selbst (Paper: 4)
    EPS = None           # Suchradius in m, None = automatisch (Paper-Regel)
    POLY_DEGREE = 6      # Grad des Polynoms für die k-Distanz-Kurve
    BUFFER_M = 20        # Puffer in m für die Funktionseinheiten
    CRS_M = 32633        # metrisches Koordinatensystem (UTM 33N)
    DATA_DIR = Path("data")   # hier werden die OSM-Downloads gespeichert
    FIG_DIR = Path("figures")

    # Welche OSM-Gebäudetypen zählen als "Wohnen"
    RES_BUILDING = [
        "residential", "apartments", "house", "detached", "terrace",
        "semidetached_house", "dormitory", "bungalow",
    ]

    # Eine feste Farbe pro Bezirk, in allen Grafiken gleich
    FARBE = {"Lend": "#257de0", "Andritz": "#f47230"}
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
def _(CRS_M, DATA_DIR, date, gpd, ox):
    def load_buildings(name, place):
        """Alle Gebäude eines Bezirks laden. Beim ersten Mal von OSM, danach aus der Datei.
        So rechnen alle in der Gruppe mit denselben Daten (OSM ändert sich ständig)."""
        datei = DATA_DIR / f"{name.lower()}_gebaeude.gpkg"
        if datei.exists():
            return gpd.read_file(datei)
        DATA_DIR.mkdir(exist_ok=True)
        gdf = ox.features_from_place(place, tags={"building": True})
        gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
        gdf = gdf[["building", "geometry"]].reset_index(drop=True).to_crs(CRS_M)
        gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].reset_index(drop=True)
        gdf["abruf"] = date.today().isoformat()  # Datum des Downloads merken
        gdf.to_file(datei)
        return gdf

    def load_boundary(name, place):
        """Bezirksgrenze laden (auch lokal gespeichert)."""
        datei = DATA_DIR / f"{name.lower()}_grenze.gpkg"
        if datei.exists():
            return gpd.read_file(datei)
        DATA_DIR.mkdir(exist_ok=True)
        grenze = ox.geocode_to_gdf(place)[["geometry"]].to_crs(CRS_M)
        grenze.to_file(datei)
        return grenze
    return load_boundary, load_buildings


@app.cell
def _(np):
    def k_distances(gdf, min_polys, max_dist=1000):
        """Für jedes Gebäude: kleinster Radius um den Schwerpunkt, in dem min_polys Gebäude liegen.

        Ein Kreis um den Schwerpunkt berührt ein Gebäude genau dann, wenn der
        Abstand Schwerpunkt -> Gebäude <= Radius ist. Darum reicht es, die
        Abstände zu sortieren: der min_polys-kleinste Abstand ist der Radius.
        (Das Gebäude selbst hat Abstand 0 und zählt mit.)
        """
        cents = gdf.geometry.centroid
        radii = []
        for c in cents:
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
        cents = gdf.geometry.centroid
        # Nachbarn = alle Gebäude mit Abstand <= eps zum Schwerpunkt
        # (= alle Gebäude, die den Kreis mit Radius eps berühren)
        i, j = gdf.sindex.query(cents, predicate="dwithin", distance=eps)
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

    def noise_share(labels):
        """Anteil Noise-Gebäude in Prozent."""
        return 100 * (labels == -1).mean()
    return eps_candidates, k_distances, noise_share, polygon_dbscan


@app.cell
def _(PLACES, load_boundary, load_buildings):
    # Daten laden (beim ersten Mal dauert das, danach kommt alles aus data/)
    gebaeude = {name: load_buildings(name, place) for name, place in PLACES.items()}
    grenzen = {name: load_boundary(name, place) for name, place in PLACES.items()}
    return gebaeude, grenzen


@app.cell
def _(RES_BUILDING, gebaeude, mo, pd):
    # Wie viele Gebäude haben nur building=yes? Die fallen beim Wohn-Filter raus.
    def art(tag):
        if tag in RES_BUILDING:
            return "Wohnen (getaggt)"
        if tag == "yes":
            return "nur building=yes"
        return "anderer Typ"

    tag_tabelle = pd.DataFrame({
        name: gdf["building"].map(art).value_counts()
        for name, gdf in gebaeude.items()
    }).T.fillna(0).astype(int)
    tag_tabelle = tag_tabelle[["Wohnen (getaggt)", "nur building=yes", "anderer Typ"]]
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
        # Funktionseinheit = alle Gebäude eines Clusters zusammenfassen und mit Puffer umhüllen
        _g = _res.assign(cluster=_labels)
        _g = _g[_g["cluster"] >= 0].dissolve(by="cluster")
        _units = _g.geometry.buffer(BUFFER_M).buffer(-BUFFER_M)

        ergebnis[_name] = dict(res=_res, E=_E, x=_x, fit=_fit, candidates=_cands,
                               eps=_eps, labels=_labels, units=_units)
    return (ergebnis,)


@app.cell
def _(ergebnis, grenzen, mo, noise_share, np, pd, tag_prozent):
    # Vergleichstabelle
    _zeilen = []
    for _name, _r in ergebnis.items():
        _lab = _r["labels"]
        _groessen = np.bincount(_lab[_lab >= 0]) if (_lab >= 0).any() else np.array([0])
        _flaeche_bezirk = grenzen[_name].area.sum()
        _zeilen.append({
            "Bezirk": _name,
            "Fläche Bezirk [km²]": round(_flaeche_bezirk / 1e6, 2),
            "Wohngebäude": len(_lab),
            "nur building=yes [%]": tag_prozent.loc[_name, "nur building=yes"],
            "Eps-Kandidaten [m]": [round(c) for c in _r["candidates"]],
            "Eps gewählt [m]": round(_r["eps"]),
            "Cluster": int(_lab.max() + 1),
            "Noise [%]": round(noise_share(_lab), 1),
            "Median Gebäude/Cluster": int(np.median(_groessen)),
            "größter Cluster": int(_groessen.max()),
            "Funktionseinheiten [% der Bezirksfläche]":
                round(100 * _r["units"].area.sum() / _flaeche_bezirk, 1),
        })
    vergleich = pd.DataFrame(_zeilen).set_index("Bezirk")
    mo.vstack([mo.md("### Vergleich der Bezirke"), vergleich])
    return


@app.cell
def _(FARBE, FIG_DIR, MIN_POLYS, ergebnis, plt):
    # Abbildung 2: k-Distanz-Kurven beider Bezirke mit gewähltem Eps
    _fig, _ax = plt.subplots(figsize=(8, 5))
    for _name, _r in ergebnis.items():
        _c = FARBE[_name]
        _ax.scatter(_r["x"], _r["E"], s=4, color=_c, alpha=0.35)
        _ax.plot(_r["x"], _r["fit"], color=_c, lw=2, label=f"{_name} (Polynom-Fit)")
        _ax.axhline(_r["eps"], color=_c, ls="--", lw=1)
        _ax.text(0.01, _r["eps"], f"Eps {_name} = {_r['eps']:.0f} m",
                 va="bottom", fontsize=9, color="#191919")
    _ax.set(title=f"k-Distanz-Kurven (MinPolys = {MIN_POLYS})",
            xlabel="Gebäude, sortiert nach k-Distanz (0 = kleinste, 1 = größte)",
            ylabel="k-Distanz [m]",
            ylim=(0, 1.3 * max(r["eps"] for r in ergebnis.values())))
    _ax.legend(frameon=False)
    _ax.grid(alpha=0.3)
    _ax.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "02_k_distanz.png", dpi=200)
    _fig
    return


@app.cell
def _(MIN_POLYS, ergebnis, noise_share, np, polygon_dbscan):
    # Sensitivität: Was passiert bei anderen Eps-Werten?
    # (dauert ein paar Sekunden, weil DBSCAN für jeden Wert neu läuft)
    EPS_TEST = np.arange(5, 205, 5)
    sensi = {}
    for _name, _r in ergebnis.items():
        _noise, _n_cl = [], []
        for _e in EPS_TEST:
            _lab = polygon_dbscan(_r["res"], _e, MIN_POLYS)
            _noise.append(noise_share(_lab))
            _n_cl.append(_lab.max() + 1)
        sensi[_name] = dict(noise=np.array(_noise), n_cl=np.array(_n_cl))
    return EPS_TEST, sensi


@app.cell
def _(
    EPS_TEST,
    FARBE,
    FIG_DIR,
    MIN_POLYS,
    ergebnis,
    noise_share,
    plt,
    polygon_dbscan,
    sensi,
):
    # Abbildung 3: Sensitivität von Noise-Anteil und Clusteranzahl
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for _name, _r in ergebnis.items():
        _c = FARBE[_name]
        _ax[0].plot(EPS_TEST, sensi[_name]["noise"], color=_c, lw=2, label=_name)
        _ax[1].plot(EPS_TEST, sensi[_name]["n_cl"], color=_c, lw=2, label=_name)
        # Kandidaten (Wendepunkte) als Punkte, gewählter Wert als großer Ring
        for _e in _r["candidates"]:
            _lab = polygon_dbscan(_r["res"], _e, MIN_POLYS)
            _ax[0].scatter(_e, noise_share(_lab), color=_c, s=30, zorder=3)
            _ax[1].scatter(_e, _lab.max() + 1, color=_c, s=30, zorder=3)
        _lab = _r["labels"]
        _ax[0].scatter(_r["eps"], noise_share(_lab), s=140, facecolor="none",
                       edgecolor="#191919", lw=1.5, zorder=4)
        _ax[1].scatter(_r["eps"], _lab.max() + 1, s=140, facecolor="none",
                       edgecolor="#191919", lw=1.5, zorder=4)
    _ax[0].set(title="Noise-Anteil sinkt immer, je größer Eps",
               xlabel="Eps [m]", ylabel="Noise-Gebäude [%]")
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
    **Achtung, Schwäche der Paper-Regel:** Der Noise-Anteil kann mit größerem Eps
    nur gleich bleiben oder sinken (ein größerer Kreis enthält immer mindestens
    so viele Nachbarn). Die Regel "Kandidat mit dem wenigsten Noise" wählt
    darum *immer den größten Kandidaten*. Wir behalten sie, weil wir das Paper
    nachbauen, zeigen aber hier, wie stark das Ergebnis von Eps abhängt.
    """)
    return


@app.cell
def _(LinearSegmentedColormap, LogNorm, np, plt):
    # Farbskala für die Karten: hellblau = kleiner Cluster, dunkelblau = großer Cluster
    BLAU = LinearSegmentedColormap.from_list("blau", ["#84b9f3", "#0e3d7e"])

    def karte(ax, res, labels, units, grenze, titel, vmax=None):
        """Gebäude nach Clustergröße eingefärbt, Noise grau, Funktionseinheiten als Umriss.
        vmax = größte Clustergröße der Farbskala (gleich setzen, wenn man Karten vergleicht)."""
        groesse = np.bincount(labels[labels >= 0], minlength=1)
        vmax = vmax or max(groesse.max(), 5)
        im_cluster = labels >= 0
        grenze.boundary.plot(ax=ax, color="#666666", lw=1, ls="--")
        # edgecolor="face" + linewidth: kleine Häuser bleiben auch auf großen Karten sichtbar
        res[~im_cluster].plot(ax=ax, color="#c8c8c8", edgecolor="face", linewidth=0.4)
        if im_cluster.any():
            res[im_cluster].assign(n=groesse[labels[im_cluster]]).plot(
                ax=ax, column="n", cmap=BLAU, edgecolor="face", linewidth=0.4,
                norm=LogNorm(vmin=4, vmax=vmax))
        units.plot(ax=ax, facecolor="none", edgecolor="#191919", lw=0.7)
        ax.set_title(titel)
        ax.set_axis_off()
    return BLAU, karte


@app.cell
def _(BLAU, FIG_DIR, LogNorm, ergebnis, grenzen, karte, np, plt):
    # Abbildung 4: Karten beider Bezirke nebeneinander
    # gleiche Farbskala für beide Karten: größter Cluster aus beiden Bezirken
    _vmax = max(max(np.bincount(r["labels"][r["labels"] >= 0], minlength=5))
                for r in ergebnis.values())
    _fig, _ax = plt.subplots(1, len(ergebnis), figsize=(16, 8))
    for _a, (_name, _r) in zip(_ax, ergebnis.items()):
        _n_cl = int(_r["labels"].max() + 1)
        karte(_a, _r["res"], _r["labels"], _r["units"], grenzen[_name],
              f"{_name}: Eps = {_r['eps']:.0f} m, {_n_cl} Cluster", vmax=_vmax)
    _sm = plt.cm.ScalarMappable(cmap=BLAU, norm=LogNorm(vmin=4, vmax=_vmax))
    _cb = _fig.colorbar(_sm, ax=_ax, shrink=0.5, label="Gebäude im Cluster (log. Skala)")
    _ticks = [t for t in [4, 10, 30, 100, 300, 1000, 3000] if t <= _vmax]
    _cb.set_ticks(_ticks, labels=[str(t) for t in _ticks])
    _cb.ax.minorticks_off()
    _fig.text(0.45, 0.1, "grau = Noise · schwarze Linie = Funktionseinheit · gestrichelt = Bezirksgrenze",
              ha="center", fontsize=10, color="#666666")
    _fig.savefig(FIG_DIR / "04_karten.png", dpi=200, bbox_inches="tight")
    _fig
    return


@app.cell
def _(FARBE, FIG_DIR, ergebnis, np, plt):
    # Abbildung 5: Wie groß sind die Cluster? (kumulierte Verteilung)
    _fig, _ax = plt.subplots(figsize=(8, 4.5))
    for _name, _r in ergebnis.items():
        _lab = _r["labels"]
        if not (_lab >= 0).any():
            continue
        _g = np.sort(np.bincount(_lab[_lab >= 0]))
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
    _fig.savefig(FIG_DIR / "05_clustergroessen.png", dpi=200)
    _fig
    return


@app.cell
def _(PLACES, ergebnis, mo):
    # Interaktiv: Eps selbst ausprobieren
    bezirk_wahl = mo.ui.dropdown(list(PLACES), value=list(PLACES)[0], label="Bezirk")
    eps_regler = mo.ui.slider(10, 200, step=5, label="Eps [m]",
                              value=int(round(ergebnis[list(PLACES)[0]]["eps"] / 5) * 5),
                              show_value=True)
    mo.vstack([mo.md("### Selbst ausprobieren"), mo.hstack([bezirk_wahl, eps_regler])])
    return bezirk_wahl, eps_regler


@app.cell
def _(
    BUFFER_M,
    MIN_POLYS,
    bezirk_wahl,
    eps_regler,
    ergebnis,
    grenzen,
    karte,
    noise_share,
    plt,
    polygon_dbscan,
):
    _res = ergebnis[bezirk_wahl.value]["res"]
    _lab = polygon_dbscan(_res, eps_regler.value, MIN_POLYS)
    _g = _res.assign(cluster=_lab)
    _g = _g[_g["cluster"] >= 0].dissolve(by="cluster")
    _units = _g.geometry.buffer(BUFFER_M).buffer(-BUFFER_M)
    _fig, _ax = plt.subplots(figsize=(9, 9))
    karte(_ax, _res, _lab, _units, grenzen[bezirk_wahl.value],
          f"{bezirk_wahl.value}: Eps = {eps_regler.value} m, {_lab.max() + 1} Cluster, "
          f"{noise_share(_lab):.0f} % Noise")
    _fig
    return


if __name__ == "__main__":
    app.run()
