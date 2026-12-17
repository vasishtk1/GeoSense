"""Geocells: the map regions the model chooses between.

Cells come from k-means clustering of photo locations, so places with many
photos (cities, Europe) get small cells and empty places get large ones.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from .geo import haversine_km, to_latlon, to_xyz


def nearest_center(xyz, centers, chunk=20000):
    """Index of the closest center for each point (both on the unit sphere)."""
    out = np.empty(len(xyz), dtype=np.int64)
    c = np.asarray(centers, dtype=np.float32).T
    for start in range(0, len(xyz), chunk):
        block = np.asarray(xyz[start:start + chunk], dtype=np.float32)
        out[start:start + chunk] = np.argmax(block @ c, axis=1)
    return out


def _mean_direction(xyz, labels, k):
    """Average position of each cluster, pushed back onto the sphere."""
    sums = np.zeros((k, 3))
    np.add.at(sums, labels, xyz)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    return sums / np.where(norms == 0, 1.0, norms)


def fit_cells(lat, lon, n_cells, min_size, seed=0):
    """Cluster locations into roughly `n_cells` cells.

    Cells with fewer than `min_size` photos are removed and their photos are
    moved to the nearest remaining cell, because the model cannot learn a
    region from a handful of examples.

    Returns (centers, labels): centers are unit vectors, labels index them.
    """
    xyz = to_xyz(lat, lon)
    km = MiniBatchKMeans(
        n_clusters=n_cells, random_state=seed, batch_size=4096, n_init=3, max_iter=200
    )
    centers = _mean_direction(xyz, km.fit_predict(xyz), n_cells)
    # Label by nearest center (the same rule used for validation and test),
    # drop cells that are too small, re-center, and repeat until stable.
    for _ in range(20):
        labels = nearest_center(xyz, centers)
        keep = np.bincount(labels, minlength=len(centers)) >= max(1, min_size)
        if keep.all():
            break
        centers = _mean_direction(xyz, nearest_center(xyz, centers[keep]), int(keep.sum()))
    else:
        labels = nearest_center(xyz, centers)
    return centers, labels


def assign_cells(lat, lon, centers):
    """Label new points (validation, test) with their nearest cell."""
    return nearest_center(to_xyz(lat, lon), centers)


def cell_table(centers, lat, lon, labels):
    """One row per cell: center location, photo count and typical size."""
    c_lat, c_lon = to_latlon(centers)
    labels = np.asarray(labels)
    dist = haversine_km(lat, lon, c_lat[labels], c_lon[labels])
    radius = pd.Series(dist).groupby(labels).median()
    k = len(centers)
    return pd.DataFrame({
        "cell": np.arange(k),
        "lat": c_lat,
        "lon": c_lon,
        "count": np.bincount(labels, minlength=k),
        "median_radius_km": radius.reindex(range(k)).to_numpy(),
    })
