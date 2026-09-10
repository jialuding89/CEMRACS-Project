"""
carte_ecosystemes.py — world map of the marine Ecopath models from EcoBase.

Reads the extraction output produced by `ecobase_extraction.py` (in the same
folder): `ecobase_species_all.csv` and `index_ecosystems.csv` under OUT_DIR.

Coordinates come from EcoBase's `geographic_extent` field, a WKT bounding
box: BOX(lon_min lat_min, lon_max lat_max). We use its centre. This is an
approximation: some models cover an entire basin (North Atlantic, Barents
Sea), in which case the centre is not very meaningful — those cases are
flagged and drawn as an empty circle instead of a filled one.

Produces three figures:
    ecomap_localisation.png   where the models are, marker size = richness
    ecomap_lambda.png         same map, colour = self-control (Lambda)
    ecomap_latitude.png       Lambda and the F metrics vs. latitude
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd

from ecobase_extraction import OUT_DIR

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 130

# `ecobase_species_all.csv` and `index_ecosystems.csv` are produced by
# ecobase_extraction.main(); `dynamics_metrics.csv` is produced separately
# (e.g. by an analysis notebook) and must key on the same `file` column as
# index_ecosystems.csv to be joinable here.
SPECIES_ALL = OUT_DIR / "ecobase_species_all.csv"
INDEX = OUT_DIR / "index_ecosystems.csv"
DYNAMICS_METRICS = "dynamics_metrics.csv"

BOX_PATTERN = re.compile(r"BOX\(\s*(-?[\d.]+)\s+(-?[\d.]+)\s*,\s*(-?[\d.]+)\s+(-?[\d.]+)\s*\)")


def load_coordinates():
    """Bounding-box centre for every retained model."""
    species = pd.read_csv(SPECIES_ALL, low_memory=False)
    models = species.drop_duplicates("model_number")[
        ["model_number", "model_name", "country", "geographic_extent",
         "ecosystem_type", "depth_mean", "temperature_mean"]
    ]
    index = pd.read_csv(INDEX)
    models = models[models.model_number.isin(index.model_number)].merge(
        index[["model_number", "file", "n_species"]], on="model_number", how="left"
    )

    def parse_box(wkt):
        m = BOX_PATTERN.search(str(wkt))
        if not m:
            return pd.Series([np.nan] * 6)
        x1, y1, x2, y2 = map(float, m.groups())
        return pd.Series([(x1 + x2) / 2, (y1 + y2) / 2, x1, y1, x2, y2])

    models[["lon", "lat", "lon_min", "lat_min", "lon_max", "lat_max"]] = \
        models.geographic_extent.apply(parse_box)
    models["lon_extent"] = models.lon_max - models.lon_min
    models["lat_extent"] = models.lat_max - models.lat_min
    # A model is considered "basin-scale" once its bounding box exceeds 20°
    # on either side: its centre is then only indicative of location.
    models["basin_scale"] = (models.lon_extent > 20) | (models.lat_extent > 20)
    return models


def draw_basemap(ax):
    """Plot a light-grey world coastline as the background for a map axis."""
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    world.plot(ax=ax, color="#eeeeee", edgecolor="#bbbbbb", linewidth=0.4, zorder=1)
    ax.set_xlim(-185, 185)
    ax.set_ylim(-92, 92)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    ax.set_xlabel("longitude (°)", fontsize=9)
    ax.set_ylabel("latitude (°)", fontsize=9)
    ax.grid(color="#dddddd", lw=0.4, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor("#999999")


def main():
    geo = load_coordinates()
    print(f"{len(geo)} models, coordinates for {int(geo.lon.notna().sum())}")
    print(f"  basin-scale (box > 20°): {int(geo.basin_scale.sum())}")

    # --- 1. plain location map -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 6.6))
    draw_basemap(ax)
    has_coords = geo.lon.notna()
    local_models, basin_models = geo[has_coords & ~geo.basin_scale], geo[has_coords & geo.basin_scale]
    ax.scatter(local_models.lon, local_models.lat, s=18 + 1.6 * local_models.n_species, c="#e63946",
               alpha=0.75, edgecolors="black", linewidths=0.5, zorder=3,
               label="local / regional model")
    ax.scatter(basin_models.lon, basin_models.lat, s=18 + 1.6 * basin_models.n_species, facecolors="none",
               edgecolors="#8d5524", linewidths=1.6, zorder=4,
               label="basin-scale model (centre only indicative)")
    for size, label in [(20, "20"), (50, "50"), (90, "90")]:
        ax.scatter([], [], s=18 + 1.6 * size, c="#e63946", alpha=0.6,
                   edgecolors="black", linewidths=0.4, label=f"{label} functional groups")
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.92, ncol=2)
    ax.set_title(f"{len(geo)} marine Ecopath models from EcoBase — "
                 "marker size: number of functional groups", fontsize=11)
    plt.tight_layout()
    plt.savefig("ecomap_localisation.png", bbox_inches="tight")
    plt.show()

    # --- 2. map coloured by Lambda (self-control) ------------------------------
    if not Path(DYNAMICS_METRICS).exists():
        print(f"{DYNAMICS_METRICS} not found: skipping the Lambda map.")
        return
    metrics = pd.read_csv(DYNAMICS_METRICS)
    metrics = metrics[metrics.stable & (metrics.V_ii_neg == 0)]
    combined = geo.merge(
        metrics[["file", "S_global", "F_bottom", "F_same", "F_top", "alpha_threshold"]],
        on="file", how="inner",
    )
    print(f"  {len(combined)} usable models plotted on the Lambda map")

    fig, ax = plt.subplots(figsize=(13, 6.6))
    draw_basemap(ax)
    vmin, vmax = np.percentile(combined.S_global, [5, 95])
    sc = ax.scatter(combined.lon, combined.lat, s=26 + 2.0 * combined.n_species, c=combined.S_global,
                    cmap="RdYlBu_r", vmin=vmin, vmax=vmax,
                    edgecolors="black", linewidths=0.5, zorder=3)
    cb = plt.colorbar(sc, ax=ax, shrink=0.72, pad=0.02)
    cb.set_label(r"$\Lambda = \langle \log(C_i V_{ii}) \rangle$", fontsize=10)
    cb.ax.text(0.5, -0.08, "stronger\nself-control", transform=cb.ax.transAxes,
               ha="center", va="top", fontsize=7.5)
    cb.ax.text(0.5, 1.02, "weaker", transform=cb.ax.transAxes,
               ha="center", va="bottom", fontsize=7.5)
    ax.set_title("Self-control across marine food webs "
                 f"({len(combined)} models; marker size: number of groups)", fontsize=11)
    plt.tight_layout()
    plt.savefig("ecomap_lambda.png", bbox_inches="tight")
    plt.show()

    # --- 3. is there a latitudinal gradient? ----------------------------------
    from scipy import stats
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, (col, label) in zip(axes, [("S_global", r"$\Lambda$"),
                                       ("F_bottom", "$F_{bottom}$"),
                                       ("F_same", "$F_{same}$"),
                                       ("F_top", "$F_{top}$")]):
        x = combined.lat.abs().to_numpy(float)
        y = combined[col].to_numpy(float)
        ax.scatter(x, y, s=24, c="#219ebc", edgecolors="black", linewidths=0.3)
        fit = np.polyfit(x, y, 1)
        xx = np.linspace(x.min(), x.max(), 20)
        ax.plot(xx, np.polyval(fit, xx), "k-", lw=1.5)
        r, pv = stats.pearsonr(x, y)
        ax.set_xlabel("absolute latitude (°)", fontsize=9)
        ax.set_title(f"{label}   r = {r:+.2f}, p = {pv:.3f}", fontsize=10)
    axes[0].set_ylabel("metric value", fontsize=9)
    plt.suptitle("Is there a latitudinal gradient in trophic control?", y=1.04)
    plt.tight_layout()
    plt.savefig("ecomap_latitude.png", bbox_inches="tight")
    plt.show()

    print("\nCorrelations with absolute latitude:")
    for col in ["S_global", "F_bottom", "F_same", "F_top", "alpha_threshold", "n_species"]:
        r, pv = stats.pearsonr(combined.lat.abs(), combined[col])
        print(f"  {col:<16} r = {r:+.3f}   p = {pv:.3f}")

    combined.to_csv("ecomap_geo_metrics.csv", index=False)
    print("\necomap_geo_metrics.csv written (coordinates + dynamics metrics)")


if __name__ == "__main__":
    main()
