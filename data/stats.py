"""Dataset statistics and charts, saved next to the processed data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.neighbors import BallTree  # noqa: E402

from .geo import EARTH_RADIUS_KM, haversine_km  # noqa: E402

DISTANCE_LEVELS_KM = [1, 25, 200, 750, 2500]


def nearest_train_km(train, other):
    """For each photo in `other`, distance to the closest training photo."""
    tree = BallTree(np.radians(train[["lat", "lon"]].to_numpy()), metric="haversine")
    dist, _ = tree.query(np.radians(other[["lat", "lon"]].to_numpy()), k=1)
    return dist[:, 0] * EARTH_RADIUS_KM


def cell_ceiling(df, cells):
    """Best possible score if the model always picked the right cell.

    The model answers with a cell's center, so even a perfect classifier is
    off by the distance from the photo to its cell center.
    """
    c = cells.set_index("cell").loc[df["cell"]]
    dist = haversine_km(df["lat"], df["lon"], c["lat"], c["lon"])
    return {f"{k}km": round(float(np.mean(dist <= k)) * 100, 1) for k in DISTANCE_LEVELS_KM}


def _country_chart(pool, sample, path):
    top = pool["country"].value_counts().head(25)
    after = sample["country"].value_counts().reindex(top.index).fillna(0)
    x = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x - 0.2, top.values, width=0.4, label="downloaded pool")
    ax.bar(x + 0.2, after.values, width=0.4, label="after per-country cap")
    ax.set_xticks(x, top.index, rotation=90)
    ax.set_ylabel("photos")
    ax.set_title("Top 25 countries before and after capping")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _map_chart(train, cells, path):
    rng = np.random.default_rng(0)
    colors = rng.random((len(cells), 3))
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.scatter(train["lon"], train["lat"], s=0.2, c=colors[train["cell"].to_numpy()], linewidths=0)
    ax.scatter(cells["lon"], cells["lat"], s=2, c="black", linewidths=0)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_title(f"Training photos colored by geocell ({len(cells)} cells, black dots are centers)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _cell_chart(cells, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(cells["count"], bins=50)
    axes[0].set_title("Photos per cell")
    axes[1].hist(np.log10(cells["median_radius_km"].clip(lower=0.1)), bins=50)
    axes[1].set_title("Cell size: log10 of median radius in km")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _top(df, n=10):
    return {k: int(v) for k, v in df["country"].value_counts().head(n).items()}


def make_stats(pool, sample, cap, train, val, test, cells, out_dir):
    """Write stats.json plus charts into out_dir/stats and return the stats."""
    stats_dir = Path(out_dir) / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    test_gap = nearest_train_km(train, test)
    stats = {
        "pool_photos": len(pool),
        "pool_countries": int(pool["country"].nunique()),
        "country_cap": int(cap),
        "sample_photos": len(sample),
        "sample_countries": int(sample["country"].nunique()),
        "top_countries_pool": _top(pool),
        "top_countries_sample": _top(sample),
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "cells": {
            "count": len(cells),
            "photos_per_cell_median": float(cells["count"].median()),
            "photos_per_cell_min": int(cells["count"].min()),
            "photos_per_cell_max": int(cells["count"].max()),
            "median_radius_km_median": round(float(cells["median_radius_km"].median()), 1),
        },
        "cell_ceiling_pct_test": cell_ceiling(test, cells),
        "test_to_nearest_train_km": {
            "median": round(float(np.median(test_gap)), 2),
            "pct_within_0.1km": round(float(np.mean(test_gap <= 0.1)) * 100, 2),
            "pct_within_1km": round(float(np.mean(test_gap <= 1)) * 100, 2),
        },
    }

    _country_chart(pool, sample, stats_dir / "countries.png")
    _map_chart(train, cells, stats_dir / "map.png")
    _cell_chart(cells, stats_dir / "cells.png")
    (stats_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
