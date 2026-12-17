import numpy as np
import pandas as pd

from data.sample import find_cap, sample_capped, split_by_group


def test_find_cap_trims_only_big_groups():
    counts = np.array([1000, 100, 10])
    cap = find_cap(counts, 300)
    assert np.minimum(counts, cap).sum() >= 300
    assert np.minimum(counts, cap - 1).sum() < 300


def test_find_cap_when_target_exceeds_total():
    assert find_cap(np.array([5, 3]), 100) == 5


def test_sample_capped_respects_cap_and_target():
    df = pd.DataFrame({"id": range(1200), "country": ["US"] * 1000 + ["FR"] * 150 + ["NA"] * 50})
    sample, cap = sample_capped(df, 400, "country", seed=1)
    assert len(sample) == 400
    assert sample["country"].value_counts().max() <= cap
    assert (sample["country"] == "NA").sum() == 50  # small groups keep everything


def test_split_keeps_sequences_together():
    df = pd.DataFrame({"id": range(1000), "sequence": [i // 10 for i in range(1000)]})
    train, val = split_by_group(df, "sequence", 0.2, seed=0)
    assert len(train) + len(val) == 1000
    assert not set(train["sequence"]) & set(val["sequence"])
    assert 0.1 < len(val) / 1000 < 0.3
