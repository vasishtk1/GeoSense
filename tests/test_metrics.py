import numpy as np
import pandas as pd

from training.metrics import cell_countries, distance_summary, score, worst_misses

CELLS = pd.DataFrame({"cell": [0, 1, 2], "lat": [48.85, 35.68, -33.87], "lon": [2.35, 139.69, 151.21]})


def test_distance_summary_levels():
    s = distance_summary([0.5, 10, 100, 1000, 5000])
    assert s["1km"] == 20.0
    assert s["200km"] == 60.0
    assert s["2500km"] == 80.0
    assert s["median_km"] == 100.0


def test_cell_countries_takes_majority():
    meta = pd.DataFrame({"cell": [0, 0, 0, 1], "country": ["FR", "FR", "BE", "JP"]})
    assert list(cell_countries(meta, 3)) == ["FR", "JP", "unknown"]


def test_score_right_and_wrong_guesses():
    truth = pd.DataFrame({
        "id": ["a", "b"], "lat": [48.86, 35.0], "lon": [2.34, 139.0], "cell": [0, 1], "country": ["FR", "JP"],
    })
    top_cells = np.array([[0, 1, 2], [2, 1, 0]])
    top_probs = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1]])
    summary, per_photo = score(top_cells, top_probs, truth, CELLS, np.array(["FR", "JP", "AU"]))
    assert summary["cell_top1_pct"] == 50.0
    assert summary["cell_top5_pct"] == 100.0
    assert summary["country_pct"] == 50.0
    assert summary["25km"] == 50.0
    assert per_photo.loc[1, "error_km"] > 7000


def test_worst_misses_are_confident_and_far():
    per_photo = pd.DataFrame({"confidence": [0.9, 0.8, 0.95], "error_km": [100.0, 9000.0, 3000.0]})
    worst = worst_misses(per_photo, n=5)
    assert list(worst["confidence"]) == [0.95, 0.8]
