"""Score location guesses by distance on the globe.

Only numpy and pandas, so these run (and are tested) without TensorFlow.
"""

import numpy as np
import pandas as pd

from data.geo import haversine_km
from data.stats import DISTANCE_LEVELS_KM


def distance_summary(dist_km):
    """Percent of guesses within each distance level, plus the median error."""
    dist_km = np.asarray(dist_km, dtype=np.float64)
    out = {f"{k}km": round(float(np.mean(dist_km <= k)) * 100, 1) for k in DISTANCE_LEVELS_KM}
    out["median_km"] = round(float(np.median(dist_km)), 1)
    return out


def cell_countries(train_meta, num_cells):
    """The most common country among the training photos in each cell.

    A cell guess counts as the right country if this matches the photo's country.
    """
    majority = train_meta.groupby("cell")["country"].agg(lambda s: s.value_counts().index[0])
    return majority.reindex(range(num_cells)).fillna("unknown").to_numpy()


def score(top_cells, top_probs, truth, cells, countries):
    """Turn top-k cell guesses into per-photo results and a summary.

    top_cells, top_probs: (n, k) arrays, best guess first
    truth: DataFrame with id, lat, lon, cell, country (one row per photo, same order)
    cells: geocells table with lat and lon of each cell center
    countries: majority country per cell, from cell_countries
    """
    top_cells = np.asarray(top_cells)
    guess = top_cells[:, 0]
    c_lat = cells["lat"].to_numpy()[guess]
    c_lon = cells["lon"].to_numpy()[guess]
    dist = haversine_km(truth["lat"], truth["lon"], c_lat, c_lon)

    per_photo = pd.DataFrame({
        "id": truth["id"].to_numpy(),
        "lat": truth["lat"].to_numpy(),
        "lon": truth["lon"].to_numpy(),
        "country": truth["country"].to_numpy(),
        "guess_cell": guess,
        "guess_lat": c_lat,
        "guess_lon": c_lon,
        "guess_country": countries[guess],
        "confidence": np.asarray(top_probs)[:, 0],
        "error_km": dist,
    })

    summary = distance_summary(dist)
    summary["country_pct"] = round(float((per_photo["country"] == per_photo["guess_country"]).mean()) * 100, 1)
    true_cell = truth["cell"].to_numpy()
    summary["cell_top1_pct"] = round(float((guess == true_cell).mean()) * 100, 1)
    summary["cell_top5_pct"] = round(float((top_cells[:, :5] == true_cell[:, None]).any(axis=1).mean()) * 100, 1)
    summary["photos"] = int(len(per_photo))
    return summary, per_photo


def worst_misses(per_photo, n=50, min_error_km=2500):
    """Confident guesses that were very far off. Useful for the results page."""
    far = per_photo[per_photo["error_km"] >= min_error_km]
    return far.sort_values("confidence", ascending=False).head(n).reset_index(drop=True)
