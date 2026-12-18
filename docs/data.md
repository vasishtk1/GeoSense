# Data

How the training data is built (Phase 0), and why each choice was made.

## Source: OpenStreetView-5M

[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) (CVPR 2024) is an open geolocation benchmark of street-level photos, licensed CC BY-SA 4.0.

What we verified about the files before writing any code:

| File | Contents | Size |
|---|---|---|
| `train.csv` | Metadata for about 4.9M training photos | 2.9 GB |
| `test.csv` | Metadata for 210,122 test photos | 116 MB |
| `images/train/00.zip` to `97.zip` | 98 zips, 50,000 photos each | about 2.5 GB each, 246 GB total |
| `images/test/00.zip` to `04.zip` | 5 zips (the last holds about 10k photos) | about 2.2 GB each |

- **Photos are shuffled across zips.** One test zip contains 217 countries in the same proportions as the full test set. So downloading a few zips gives a fair random sample of the world.
- **The dataset is less lopsided than most.** The largest country (US) is about 11% of photos, followed by Russia, Australia, Brazil and Canada.
- **Photos are 512 pixels tall** with varying widths (4:3 and 16:9), around 49 KB each.

## Pipeline

Code lives in `data/`. Run it with `notebooks/00_prepare_data.ipynb` in Colab, or `python -m data.prepare`.

1. **Download** `train.csv`, `test.csv`, the first 6 training zips (about 300k photos) and test zip 00 (50k photos).
2. **Sample 200k photos with a per-country cap.** The cap is the smallest number that still leaves 200k photos, so only the largest countries are trimmed and small countries keep everything.
3. **Split train and validation by capture sequence** (5% validation). Photos from the same sequence are a few meters apart and nearly identical. If one landed in training and its twin in validation, the validation score would be inflated.
4. **Cluster training locations into geocells** with k-means (1000 to start). Clustering happens on 3D points on a sphere, so locations on either side of the date line count as close. Cells with fewer than 30 photos are merged into their neighbors. Validation and test photos are labeled with their nearest cell.
5. **Save metadata, geocells and statistics** (see below).
6. **Resize and package.** Each photo is resized so its shorter side is 256 pixels, keeping its aspect ratio (the final 224 by 224 crop is chosen during training). Photos are written into TFRecord shards of about 2000 photos each.

The test set is not capped. It keeps the official distribution, so results can be compared with published numbers.

### Small details that matter

- **Namibia's country code is "NA".** By default pandas reads that as a missing value, so the metadata is read with that behavior turned off.
- **No horizontal flips during training.** Flipping a photo swaps which side of the road cars drive on and mirrors text on signs, both of which are clues.

## Output

```
geosense-data/
  tfrecords/train/   train-00000-of-000NN.tfrecord ...
  tfrecords/val/
  tfrecords/test/
  metadata/          train.parquet, val.parquet, test.parquet (id, lat, lon, cell, country, region, city, sequence)
  geocells.csv       cell, lat, lon, count, median_radius_km
  stats/             stats.json, countries.png, map.png, cells.png
  info.json          settings used and counts written
```

Each TFRecord holds `image` (JPEG bytes), `id`, `lat`, `lon`, `cell` and `country`. `data.records.feature_spec()` describes how to read them.

The output is stored in a private Hugging Face dataset, `vasishtk1/geosense-data`. Training sessions download it with `data.hub.pull`.

## Statistics worth reading

`stats/stats.json` includes two numbers that matter for interpreting results later:

- **Cell ceiling:** the best score possible if the model always picked the correct cell, since a prediction is placed at the cell's center. If the ceiling at 1 km is near 0%, a 1 km score near 0% is expected, not a model failure.
- **Test to nearest training photo:** how far each test photo is from the closest training photo. A large share within 0.1 km would mean the test set overlaps training locations, and scores would be optimistic.

## Results of the full run

First full run, December 2026 (6 training zips, test zip 00).

| | |
|---|---|
| Downloaded pool | 300,000 photos from 207 countries |
| Kept after the country cap | 200,000 photos, all 207 countries, at most 7,498 per country |
| Train / validation / test | 190,206 / 9,794 / 50,000 |
| Failed to decode | 0 |
| Geocells | 951 (30 to 1,144 photos each, median 170) |
| Typical cell size | median distance from photo to cell center is 39 km |
| Processed size | about 6.5 GB |

The cap only trimmed the biggest countries. The US went from 74,542 photos (25% of the pool) to 7,498, and countries like Germany, France, Russia, Japan, Australia, Brazil, the UK and Sweden were trimmed to the same cap.

**Cell ceiling on the test set** (best possible score with these cells):

| 1 km | 25 km | 200 km | 750 km | 2500 km |
|---|---|---|---|---|
| 0.0% | 4.8% | 63.3% | 95.7% | 99.7% |

So scores at 1 km and 25 km will stay near zero no matter how good the classifier is. The 200 km and 750 km levels are the ones to watch.

**Test to nearest training photo:** median 14.7 km, and 0% of test photos are within 1 km of a training photo. The test set does not overlap training locations.
