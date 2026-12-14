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
    # Housing in Lend (Graz): polygon DBSCAN

    Reproduction of the method from *Identifying urban land use social functional units:
    a case study using OSM data* (IJDE 2021).

    **Workflow:** load buildings from OSM (and save them locally) → how many can be
    identified as residential? → estimate the search radius Eps → cluster the buildings →
    merge clusters into functional units.
    """)
    return


@app.cell
def _(Path):
    # ---- Settings: everything can be changed here ----
    PLACES = {  # study area: short name -> OSM search term
        "Lend": "Lend, Graz, Austria",
    }
    MIN_POLYS = 4        # minimum number of buildings in the neighbourhood, incl. the building itself (paper: 4)
    EPS = None           # search radius in m, None = automatic
    POLY_DEGREE = 6      # degree of the polynomial for the k-distance curve
    BUFFER_M = 20        # buffer in m for the functional units
    CRS_M = 32633        # coordinate reference system (UTM 33N)
    DATA_DIR = Path("data")      # OSM downloads are stored here
    FIG_DIR = Path("figures")    # figures are saved here
    YES_IN_LANDUSE = False  # True: building=yes counts as residential if it lies in landuse=residential
    BASEMAP = True       # light grey background map on the map figures (needs contextily + internet)

    # Which OSM building types count as "residential"
    RES_BUILDING = [
        "residential", "apartments", "house", "detached", "terrace",
        "semidetached_house", "dormitory", "bungalow",
    ]

    # Colour for the district, the same in all figures
    COLOR = dict(zip(PLACES, ["#257de0", "#f47230", "#00b894", "#8e44ad"]))
    return (
        BASEMAP,
        BUFFER_M,
        COLOR,
        CRS_M,
        DATA_DIR,
        EPS,
        FIG_DIR,
        MIN_POLYS,
        PLACES,
        POLY_DEGREE,
        RES_BUILDING,
        YES_IN_LANDUSE,
    )


@app.cell
def _(CRS_M, DATA_DIR, date, gpd, ox):
    # Note: the file names (_gebaeude, _grenze, _landuse) and the column "abruf"
    # are kept in German on purpose, so the already downloaded files in data/
    # are still found. Otherwise the notebook would download OSM again and the
    # results could change.

    def load_buildings(name, place):
        """Load all buildings of a district. The first time from OSM, after that from the file.
        This way everyone in the group works with the same data (OSM changes all the time)."""
        file = DATA_DIR / f"{name.lower()}_gebaeude.parquet"
        if file.exists():
            return gpd.read_parquet(file)
        DATA_DIR.mkdir(exist_ok=True)
        gdf = ox.features_from_place(place, tags={"building": True})
        gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
        gdf = gdf[["building", "geometry"]].reset_index(drop=True).to_crs(CRS_M)
        gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].reset_index(drop=True)
        gdf["abruf"] = date.today().isoformat()  # remember the download date
        gdf.to_parquet(file)
        return gdf

    def load_boundary(name, place):
        """Load the district boundary (also saved locally)."""
        file = DATA_DIR / f"{name.lower()}_grenze.parquet"
        if file.exists():
            return gpd.read_parquet(file)
        DATA_DIR.mkdir(exist_ok=True)
        boundary = ox.geocode_to_gdf(place)[["geometry"]].to_crs(CRS_M)
        boundary.to_parquet(file)
        return boundary

    def load_landuse(name, place):
        """Load residential areas (landuse=residential), saved locally."""
        file = DATA_DIR / f"{name.lower()}_landuse.parquet"
        if file.exists():
            return gpd.read_parquet(file)
        DATA_DIR.mkdir(exist_ok=True)
        lu = ox.features_from_place(place, tags={"landuse": "residential"})
        lu = lu[lu.geometry.type.isin(["Polygon", "MultiPolygon"])]
        lu = lu[["geometry"]].reset_index(drop=True).to_crs(CRS_M)
        lu.to_parquet(file)
        return lu

    return load_boundary, load_buildings, load_landuse


@app.cell
def _(np):
    def k_distances(gdf, min_polys, max_dist=1000):
        """For each building: smallest radius around its centroid that contains min_polys buildings.

        A circle around the centroid touches a building exactly when the
        distance centroid -> building is <= radius. So it is enough to sort
        the distances: the min_polys-th smallest distance is the radius.
        (The building itself has distance 0 and is counted.)
        """
        radii = []
        for c in gdf.geometry.centroid:
            # only look at buildings within max_dist (faster)
            nearby = gdf.sindex.query(c, predicate="dwithin", distance=max_dist)
            d = np.sort(gdf.geometry.iloc[nearby].distance(c).to_numpy())
            # buildings with fewer than min_polys neighbours are noise anyway
            radii.append(d[min_polys - 1] if len(d) >= min_polys else max_dist)
        return np.sort(radii)

    def eps_candidates(E, degree):
        """Eps candidates = inflection points of the fitted k-distance curve."""
        x = np.linspace(0, 1, len(E))
        coef = np.polyfit(x, E, degree)
        roots = np.roots(np.polyder(coef, 2))  # 2nd derivative = 0
        roots = roots[np.isreal(roots)].real
        roots = roots[(roots > 0) & (roots < 1)]
        candidates = [float(v) for v in np.polyval(coef, roots) if v > 1]
        return x, np.polyval(coef, x), sorted(candidates)

    def polygon_dbscan(gdf, eps, min_polys):
        """DBSCAN for polygons. Result: cluster number per building, -1 = noise."""
        # neighbours = all buildings with distance <= eps to the centroid
        # (= all buildings that touch the circle with radius eps)
        i, j = gdf.sindex.query(gdf.geometry.centroid, predicate="dwithin", distance=eps)
        neighbors = [set() for _ in range(len(gdf))]
        for a, b in zip(i, j):
            neighbors[a].add(b)
        is_core = np.array([len(n) >= min_polys for n in neighbors])  # as in the paper
        for a, b in zip(i, j):
            neighbors[b].add(a)  # symmetric so clusters can merge

        labels = np.full(len(gdf), -1)
        cluster_id = 0
        for start in range(len(gdf)):
            if labels[start] != -1 or not is_core[start]:
                continue
            labels[start] = cluster_id
            todo = [start]
            while todo:
                k = todo.pop()
                if not is_core[k]:  # border buildings are not expanded further
                    continue
                for n in neighbors[k]:
                    if labels[n] == -1:
                        labels[n] = cluster_id
                        todo.append(n)
            cluster_id += 1
        return labels

    def make_units(gdf, labels, buffer_m):
        """Functional unit = merge all buildings of a cluster and wrap them with a buffer."""
        g = gdf.assign(cluster=labels)
        g = g[g["cluster"] >= 0].dissolve(by="cluster")
        return g.geometry.buffer(buffer_m).buffer(-buffer_m)

    def noise_share(labels):
        """Share of noise buildings in percent."""
        return 100 * (labels == -1).mean()

    def cluster_sizes(labels):
        """Number of buildings per cluster."""
        return np.bincount(labels[labels >= 0], minlength=1)

    return (
        cluster_sizes,
        eps_candidates,
        k_distances,
        make_units,
        noise_share,
        polygon_dbscan,
    )


@app.cell
def _(PLACES, load_boundary, load_buildings, load_landuse):
    # Load data (takes a while the first time, after that everything comes from data/)
    buildings = {name: load_buildings(name, place) for name, place in PLACES.items()}
    boundaries = {name: load_boundary(name, place) for name, place in PLACES.items()}
    landuse = {name: load_landuse(name, place) for name, place in PLACES.items()}
    return boundaries, buildings, landuse


@app.cell
def _(RES_BUILDING, buildings, mo, pd):
    # How many buildings can be identified as residential at all?
    # Buildings tagged only building=yes are dropped by the residential filter.
    def _kind(tag):
        if tag in RES_BUILDING:
            return "residential (tagged)"
        if tag == "yes":
            return "only building=yes"
        return "other type"

    _columns = ["residential (tagged)", "only building=yes", "other type"]
    tag_table = pd.DataFrame(
        {name: gdf["building"].map(_kind).value_counts() for name, gdf in buildings.items()}
    ).T.reindex(columns=_columns).fillna(0).astype(int)
    tag_percent = (100 * tag_table.div(tag_table.sum(axis=1), axis=0)).round(1)

    _download = {name: gdf["abruf"].iloc[0] for name, gdf in buildings.items()}
    mo.vstack([
        mo.md(f"### Building tags (OSM download: {_download})"),
        mo.md("Count:"), tag_table,
        mo.md("Share in %:"), tag_percent,
    ])
    return (tag_percent,)


@app.cell
def _(FIG_DIR, plt, tag_percent):
    # Figure 1: what share of the buildings can be identified as residential at all?
    _colors = {"residential (tagged)": "#00b894", "only building=yes": "#f2a600", "other type": "#c8c8c8"}
    _fig, _ax = plt.subplots(figsize=(9, 2.6))
    _left = [0] * len(tag_percent)
    for _column, _color in _colors.items():
        _values = tag_percent[_column]
        _ax.barh(tag_percent.index, _values, left=_left, color=_color,
                 edgecolor="white", linewidth=2, label=_column)
        for _y, (_l, _w) in enumerate(zip(_left, _values)):
            if _w >= 6:  # only add a label if the bar is wide enough
                _ax.text(_l + _w / 2, _y, f"{_w:.0f} %", ha="center", va="center", fontsize=9)
        _left = [a + b for a, b in zip(_left, _values)]
    _ax.set(xlim=(0, 100), xlabel="Share of all buildings [%]",
            title="How many buildings are tagged as residential?")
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
    YES_IN_LANDUSE,
    boundaries,
    buildings,
    eps_candidates,
    k_distances,
    landuse,
    make_units,
    noise_share,
    np,
    polygon_dbscan,
):
    # The whole analysis (runs once for each entry in PLACES)
    results = {}
    for _name, _gdf in buildings.items():
        _is_residential = _gdf["building"].isin(RES_BUILDING)
        if YES_IN_LANDUSE:
            _residential_area = landuse[_name].union_all()
            _is_residential |= (_gdf["building"] == "yes") & _gdf.geometry.centroid.within(_residential_area)
        # keep only buildings whose centre lies inside the district
        _inside = _gdf.geometry.centroid.within(boundaries[_name].union_all())
        _is_residential &= _inside
        _res = _gdf[_is_residential].reset_index(drop=True)
        _E = k_distances(_res, MIN_POLYS)
        _x, _fit, _cands = eps_candidates(_E, POLY_DEGREE)
        _cands = _cands or [float(np.percentile(_E, 90))]  # in case no inflection point is found

        if EPS is not None:
            _eps = EPS
        else:
            # paper rule: the candidate that leaves the fewest buildings as noise
            _eps = min(_cands, key=lambda e: noise_share(polygon_dbscan(_res, e, MIN_POLYS)))

        _labels = polygon_dbscan(_res, _eps, MIN_POLYS)
        results[_name] = dict(res=_res, E=_E, x=_x, fit=_fit, candidates=_cands, eps=_eps,
                              labels=_labels, units=make_units(_res, _labels, BUFFER_M))
    return (results,)


@app.cell
def _(
    boundaries,
    cluster_sizes,
    mo,
    noise_share,
    np,
    pd,
    results,
    tag_percent,
):
    # Results table: the most important figures
    _rows = {}
    for _name, _r in results.items():
        _lab = _r["labels"]
        _sizes = cluster_sizes(_lab)
        _area = boundaries[_name].area.sum() / 1e6  # km²
        _share = 100 * _r["units"].union_all().area / 1e6 / _area if len(_r["units"]) else 0.0
        _rows[_name] = {
            "District area [km²]": round(_area, 2),
            "Residential buildings (tagged)": len(_lab),
            "Residential buildings per km²": round(len(_lab) / _area),
            "Only building=yes [%]": float(tag_percent.loc[_name, "only building=yes"]),
            "Eps candidates [m]": ", ".join(str(round(c)) for c in _r["candidates"]),
            "Eps chosen [m]": round(_r["eps"]),
            "Clusters": int(_lab.max() + 1),
            "Noise [%]": round(noise_share(_lab), 1),
            "Median buildings/cluster": int(np.median(_sizes)),
            "Largest cluster (buildings)": int(_sizes.max()),
            "Functional units [% of district area]": round(_share, 1),
        }
    _comparison = pd.DataFrame(_rows)
    mo.vstack([mo.md("### Results"), _comparison])
    return


@app.cell
def _(BASEMAP, CRS_M, np):
    # Map elements. Scale bar and north arrow use only matplotlib.
    # The data is in UTM (metres), so 1 map unit = 1 m and "up" = north
    # (grid north; in Graz the difference to true north is under 1°).
    from matplotlib.font_manager import FontProperties
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
    from matplotlib.patches import Polygon
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    def _white_box(box):
        """Light white background so the element never collides with the data."""
        box.patch.set_facecolor("white")
        box.patch.set_alpha(0.85)
        box.patch.set_edgecolor("none")

    def add_scale_bar(ax, loc="upper left", frac=0.25):
        """Scale bar, about frac of the map width, rounded to 1/2/5 x 10^n m."""
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        target = (x1 - x0) * frac
        power = 10 ** np.floor(np.log10(target))
        length = max(s * power for s in [1, 2, 5] if s * power <= target)
        label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
        bar = AnchoredSizeBar(ax.transData, length, label, loc=loc,
                              pad=0.5, borderpad=0.8, sep=4, frameon=True,
                              size_vertical=0.008 * (y1 - y0), color="black",
                              fontproperties=FontProperties(size=9))
        _white_box(bar)
        ax.add_artist(bar)

    def add_north_arrow(ax, loc="upper right"):
        """Small classic north arrow: half black, half white, with an N on top."""
        arrow = DrawingArea(16, 26)
        tip, left, notch, right = (8, 26), (1, 0), (8, 7), (15, 0)
        arrow.add_artist(Polygon([tip, left, notch], closed=True,
                                 facecolor="black", edgecolor="black", lw=0.8))
        arrow.add_artist(Polygon([tip, notch, right], closed=True,
                                 facecolor="white", edgecolor="black", lw=0.8))
        n = TextArea("N", textprops=dict(fontsize=10, fontweight="bold"))
        box = AnchoredOffsetbox(loc=loc, child=VPacker(children=[n, arrow], align="center", pad=0, sep=2),
                                pad=0.4, borderpad=0.8, frameon=True)
        _white_box(box)
        ax.add_artist(box)

    def add_basemap(ax):
        """Light grey background map (Esri World Light Gray, no API key needed).
        Needs the package contextily and internet on the first run.
        If that is missing, the map is simply drawn without a background.
        (CartoDB Positron would look similar but now needs an API key.)"""
        if not BASEMAP:
            return
        try:
            import contextily as cx
            # the attribution (source of the tiles) is added automatically at the bottom
            cx.add_basemap(ax, crs=CRS_M, source=cx.providers.Esri.WorldGrayCanvas,
                           attribution_size=6, zorder=0)
        except Exception as err:
            print(f"No basemap: {err}")

    return add_basemap, add_north_arrow, add_scale_bar


@app.cell
def _(COLOR, FIG_DIR, MIN_POLYS, plt, results):
    # Figure 2: k-distance curve with the chosen Eps (one panel per district)
    _n = len(results)
    _fig, _ax = plt.subplots(1, _n, figsize=(7 * _n, 5), squeeze=False)
    for _a, (_name, _r) in zip(_ax[0], results.items()):
        _a.scatter(_r["x"], _r["E"], s=3, color=COLOR[_name], alpha=0.5, label="k-distance")
        _a.plot(_r["x"], _r["fit"], c="black", lw=1.5, label="polynomial fit")
        _a.axhline(_r["eps"], c="green", ls="--", label=f"chosen: {_r['eps']:.0f} m")
        _a.set(title=f"{_name}: k-distance (MinPolys={MIN_POLYS})",
               xlabel="sorted index", ylabel="Eps [m]")
        _a.legend()
    _fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    _fig.savefig(FIG_DIR / "02_k_distance.png", dpi=200)
    _fig
    return


@app.cell
def _(
    FIG_DIR,
    LinearSegmentedColormap,
    LogNorm,
    MIN_POLYS,
    add_basemap,
    add_north_arrow,
    add_scale_bar,
    boundaries,
    cluster_sizes,
    plt,
    results,
):
    # Figure 3: clusters, the darker, the more buildings in the cluster (noise = grey)
    _n = len(results)
    _fig, _ax = plt.subplots(1, _n, figsize=(8 * _n, 8), squeeze=False, layout="constrained")

    # colour scale from MinPolys up to the largest cluster
    _vmax = max(max(cluster_sizes(r["labels"]).max(), MIN_POLYS + 1) for r in results.values())
    _norm = LogNorm(vmin=MIN_POLYS, vmax=_vmax)
    _blue = LinearSegmentedColormap.from_list("blue", ["#84b9f3", "#0e3d7e"])

    for _a, (_name, _r) in zip(_ax[0], results.items()):
        _res, _lab = _r["res"], _r["labels"]
        _in = _lab >= 0
        _size = cluster_sizes(_lab)
        _n_cl = int(_lab.max() + 1)
        boundaries[_name].boundary.plot(ax=_a, color="#666666", lw=1, ls="--")
        _res[~_in].plot(ax=_a, color="#c8c8c8", edgecolor="face", linewidth=0.4)
        if _in.any():
            _res[_in].assign(n=_size[_lab[_in]]).plot(
                ax=_a, column="n", cmap=_blue, norm=_norm, edgecolor="face", linewidth=0.4)
        _a.set_title(f"{_name}: clusters (Eps={_r['eps']:.0f} m, {_n_cl} clusters)")
        _a.set_xticks([])  # no coordinate numbers
        _a.set_yticks([])
        _a.set_xlabel("")  # remove the automatic "Easting" label
        _a.set_ylabel("")  # remove the automatic "Northing" label
        _a.margins(0.03)  # optional: small gap between boundary and frame
        for _s in _a.spines.values():  # the 4 map edges form the frame
                _s.set_visible(True)
                _s.set_color("black")
                _s.set_linewidth(1)
        add_basemap(_a)
        add_scale_bar(_a)
        add_north_arrow(_a)

    _fig.colorbar(plt.cm.ScalarMappable(norm=_norm, cmap=_blue), ax=_ax[0].tolist(),
                  shrink=0.6, label="Buildings in cluster (log scale)")
    FIG_DIR.mkdir(exist_ok=True)
    _fig.savefig(FIG_DIR / "03_clusters.png", dpi=200)
    _fig
    return


@app.cell
def _(
    FIG_DIR,
    add_basemap,
    add_north_arrow,
    add_scale_bar,
    boundaries,
    plt,
    results,
):
    # Figure 4: functional units (filled, semi-transparent) on top of the buildings
    _n = len(results)
    _fig, _ax = plt.subplots(1, _n, figsize=(8 * _n, 8), squeeze=False, layout="constrained")
    for _a, (_name, _r) in zip(_ax[0], results.items()):
        boundaries[_name].boundary.plot(ax=_a, color="#666666", lw=1, ls="--")
        _r["units"].plot(ax=_a, facecolor="crimson", alpha=0.25, edgecolor="none")
        _r["res"].plot(ax=_a, color="#8c8c8c")
        _r["units"].plot(ax=_a, facecolor="none", edgecolor="crimson", linewidth=1)
        _a.set_title(f"{_name}: functional units ({len(_r['units'])} units)")
        _a.set_xticks([])  # no coordinate numbers
        _a.set_yticks([])
        _a.set_xlabel("")  # remove the automatic "Easting" label
        _a.set_ylabel("")  # remove the automatic "Northing" label
        _a.margins(0.03)  # optional: small gap between boundary and frame
        for _s in _a.spines.values():  # the 4 map edges form the frame
            _s.set_visible(True)
            _s.set_color("black")
            _s.set_linewidth(1)
        add_basemap(_a)
        add_scale_bar(_a)
        add_north_arrow(_a)
    FIG_DIR.mkdir(exist_ok=True)
    _fig.savefig(FIG_DIR / "04_functional_units.png", dpi=200)
    _fig
    return


@app.cell
def _(
    COLOR,
    FIG_DIR,
    MIN_POLYS,
    noise_share,
    np,
    plt,
    polygon_dbscan,
    results,
):
    # Figure 5: how strongly does the result depend on Eps?
    # (takes a while, because DBSCAN runs again for every value)
    _eps_test = np.arange(5, 205, 5)
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for _name, _r in results.items():
        _c = COLOR[_name]
        _labs = [polygon_dbscan(_r["res"], _e, MIN_POLYS) for _e in _eps_test]
        _ax[0].plot(_eps_test, [noise_share(_l) for _l in _labs], color=_c, lw=2, label=_name)
        _ax[1].plot(_eps_test, [_l.max() + 1 for _l in _labs], color=_c, lw=2, label=_name)
        for _e in _r["candidates"]:  # candidates (inflection points) as dots
            _l = polygon_dbscan(_r["res"], _e, MIN_POLYS)
            _ax[0].scatter(_e, noise_share(_l), color=_c, s=30, zorder=3)
            _ax[1].scatter(_e, _l.max() + 1, color=_c, s=30, zorder=3)
        # chosen value as a large ring
        _l = _r["labels"]
        _ax[0].scatter(_r["eps"], noise_share(_l), s=140, facecolor="none", edgecolor="#191919", lw=1.5, zorder=4)
        _ax[1].scatter(_r["eps"], _l.max() + 1, s=140, facecolor="none", edgecolor="#191919", lw=1.5, zorder=4)
    _ax[0].set(title="Noise share decreases as Eps grows", xlabel="Eps [m]", ylabel="Noise buildings [%]")
    _ax[1].set(title="Number of clusters", xlabel="Eps [m]", ylabel="Clusters")
    for _a in _ax:
        _a.grid(alpha=0.3)
        _a.spines[["top", "right"]].set_visible(False)
        _a.legend(frameon=False)
    _fig.text(0.5, -0.02, "Dots = Eps candidates (inflection points), ring = chosen by the paper rule",
              ha="center", fontsize=9, color="#666666")
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "05_sensitivity.png", dpi=200, bbox_inches="tight")
    _fig
    return


@app.cell
def _(COLOR, FIG_DIR, cluster_sizes, np, plt, results):
    # Figure 6: how large are the clusters? (cumulative distribution)
    _fig, _ax = plt.subplots(figsize=(8, 4.5))
    for _name, _r in results.items():
        _lab = _r["labels"]
        if not (_lab >= 0).any():
            continue
        _g = np.sort(cluster_sizes(_lab))
        _share = np.arange(1, len(_g) + 1) / len(_g) * 100
        _ax.step(_g, _share, where="post", color=COLOR[_name], lw=2,
                 label=f"{_name} (median {np.median(_g):.0f})")
    _ax.set(xscale="log", xlabel="Buildings per cluster (log)",
            ylabel="Share of clusters [%]",
            title="Cluster sizes: share of clusters with at most x buildings")
    _ax.grid(alpha=0.3)
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(frameon=False)
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "06_cluster_sizes.png", dpi=200)
    _fig
    return


if __name__ == "__main__":
    app.run()
