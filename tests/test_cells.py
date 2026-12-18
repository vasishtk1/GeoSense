import numpy as np

from data.cells import assign_cells, cell_table, fit_cells


def _points(seed=0):
    rng = np.random.default_rng(seed)
    # a dense city cluster plus sparse points everywhere
    city_lat = 48.85 + rng.normal(0, 0.05, 3000)
    city_lon = 2.35 + rng.normal(0, 0.05, 3000)
    world_lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 2000)))
    world_lon = rng.uniform(-180, 180, 2000)
    return np.concatenate([city_lat, world_lat]), np.concatenate([city_lon, world_lon])


def test_cells_respect_min_size_and_are_contiguous():
    lat, lon = _points()
    centers, labels = fit_cells(lat, lon, n_cells=60, min_size=20, seed=0)
    counts = np.bincount(labels, minlength=len(centers))
    assert counts.min() >= 20
    assert labels.max() == len(centers) - 1
    assert np.allclose(np.linalg.norm(centers, axis=1), 1.0)


def test_dense_areas_get_smaller_cells():
    lat, lon = _points()
    centers, labels = fit_cells(lat, lon, n_cells=60, min_size=20, seed=0)
    table = cell_table(centers, lat, lon, labels)
    near_paris = (abs(table["lat"] - 48.85) < 1) & (abs(table["lon"] - 2.35) < 1)
    # how many cells k-means puts in the city depends on the library version,
    # but those cells should always be far tighter than the sparse ones
    assert near_paris.sum() >= 1
    assert table.loc[near_paris, "median_radius_km"].max() < table.loc[~near_paris, "median_radius_km"].median() / 10


def test_assign_matches_training_labels():
    lat, lon = _points()
    centers, labels = fit_cells(lat, lon, n_cells=40, min_size=20, seed=0)
    assert (assign_cells(lat, lon, centers) == labels).all()
