"""Download OpenStreetView-5M files and read the parts of the metadata we need.

The source dataset lives at huggingface.co/datasets/osv5m/osv5m:
  train.csv            metadata for about 4.9M training photos (2.9 GB)
  test.csv             metadata for about 210k test photos
  images/train/NN.zip  98 zips of about 50k photos each (2.5 GB each)
  images/test/NN.zip   5 zips (the last one is smaller, about 10k photos)
Photos are shuffled across zips, so any one zip is a random global sample.
"""

import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

SOURCE_REPO = "osv5m/osv5m"
META_COLUMNS = ["id", "latitude", "longitude", "country", "sequence", "region", "city"]


def fetch(filename, work_dir):
    """Download one file from the source dataset (skipped if already present)."""
    return Path(hf_hub_download(
        repo_id=SOURCE_REPO, repo_type="dataset", filename=filename, local_dir=work_dir
    ))


def zip_index(zip_paths):
    """Table of every photo inside the given zips: id, zip path, member name."""
    rows = []
    for path in zip_paths:
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if member.endswith(".jpg"):
                    rows.append((Path(member).stem, str(path), member))
    return pd.DataFrame(rows, columns=["id", "zip_path", "member"])


def read_metadata(csv_path, keep_ids, chunksize=500_000):
    """Read only the useful columns, and only rows whose id is in `keep_ids`.

    keep_default_na=False matters: otherwise pandas reads the country code
    "NA" (Namibia) as a missing value.
    """
    parts = []
    reader = pd.read_csv(
        csv_path,
        usecols=META_COLUMNS,
        dtype={c: str for c in ["id", "country", "sequence", "region", "city"]},
        keep_default_na=False,
        na_values={"latitude": [""], "longitude": [""]},
        chunksize=chunksize,
    )
    for chunk in reader:
        parts.append(chunk[chunk["id"].isin(keep_ids)])
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
    df = df.dropna(subset=["lat", "lon"])
    df["country"] = df["country"].replace("", "unknown")
    # A photo without a sequence id is treated as its own sequence.
    df["sequence"] = df["sequence"].where(df["sequence"] != "", "solo_" + df["id"])
    return df


def load_split(csv_path, zip_paths):
    """Metadata for every photo in the zips, joined with where to find its image."""
    index = zip_index(zip_paths)
    meta = read_metadata(csv_path, set(index["id"]))
    return meta.merge(index, on="id", how="inner")
