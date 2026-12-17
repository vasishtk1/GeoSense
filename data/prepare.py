"""Phase 0: turn raw OpenStreetView-5M into a small, balanced, ready-to-train dataset.

Run from the repo root:
    python -m data.prepare --work-dir /content/work --out-dir /content/geosense-data

Add --quick for a small trial run (one zip, 20k photos) to check that
everything works before the full run.

Steps:
  1. Download metadata and a few image zips
  2. Sample photos with a per-country cap
  3. Split train / validation by capture sequence
  4. Cluster training locations into geocells
  5. Save metadata, geocells and statistics
  6. Resize photos and write TFRecord files
"""

import argparse
import json
import os
import time
from pathlib import Path

from .cells import assign_cells, cell_table, fit_cells
from .download import fetch, load_split
from .records import write_split
from .sample import sample_capped, split_by_group
from .stats import make_stats

KEEP_COLUMNS = ["id", "lat", "lon", "cell", "country", "region", "city", "sequence"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-dir", default="/content/work", help="where raw downloads go")
    p.add_argument("--out-dir", default="/content/geosense-data", help="where processed data goes")
    p.add_argument("--train-zips", type=int, default=6, help="how many training zips to download (about 50k photos each)")
    p.add_argument("--test-zips", default="0", help="comma separated test zip numbers, 0 to 4")
    p.add_argument("--target", type=int, default=200_000, help="photos in train + validation")
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--cells", type=int, default=1000, help="number of geocells to start from")
    p.add_argument("--min-cell-size", type=int, default=30, help="smaller cells get merged away")
    p.add_argument("--short-side", type=int, default=256, help="resize so the shorter side is this many pixels")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="small trial run")
    args = p.parse_args(argv)
    if args.quick:
        args.train_zips, args.test_zips = 1, "4"
        args.target, args.cells, args.min_cell_size = 20_000, 100, 20
    return args


def main(argv=None):
    args = parse_args(argv)
    work, out = Path(args.work_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    def log(msg):
        print(f"[{time.time() - start:7.0f}s] {msg}", flush=True)

    log("1/6 downloading metadata and image zips")
    train_csv = fetch("train.csv", work)
    test_csv = fetch("test.csv", work)
    train_zips = [fetch(f"images/train/{i:02d}.zip", work) for i in range(args.train_zips)]
    test_zips = [fetch(f"images/test/{int(i):02d}.zip", work) for i in args.test_zips.split(",")]

    log("   reading metadata")
    pool = load_split(train_csv, train_zips)
    test = load_split(test_csv, test_zips)
    log(f"   pool: {len(pool)} photos from {pool['country'].nunique()} countries, test: {len(test)}")

    log("2/6 sampling with a per-country cap")
    sample, cap = sample_capped(pool, args.target, "country", args.seed)
    log(f"   kept {len(sample)} photos, at most {cap} per country")

    log("3/6 splitting by capture sequence")
    train, val = split_by_group(sample, "sequence", args.val_fraction, args.seed)
    log(f"   train {len(train)}, val {len(val)}")

    log("4/6 clustering geocells")
    centers, labels = fit_cells(train["lat"], train["lon"], args.cells, args.min_cell_size, args.seed)
    train["cell"] = labels
    val["cell"] = assign_cells(val["lat"], val["lon"], centers)
    test["cell"] = assign_cells(test["lat"], test["lon"], centers)
    cells = cell_table(centers, train["lat"], train["lon"], train["cell"])
    log(f"   {len(cells)} cells")

    log("5/6 saving metadata, geocells and statistics")
    train = train.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    test = test.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    (out / "metadata").mkdir(exist_ok=True)
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df[KEEP_COLUMNS].to_parquet(out / "metadata" / f"{name}.parquet", index=False)
    cells.to_csv(out / "geocells.csv", index=False)
    stats = make_stats(pool, sample, cap, train, val, test, cells, out)
    log("   " + json.dumps(stats["cells"]))

    log("6/6 resizing photos and writing TFRecords")
    options = {"short_side": args.short_side, "max_long": 2 * args.short_side}
    written = {}
    for name, df in [("train", train), ("val", val), ("test", test)]:
        written[name] = write_split(df, name, out, options, args.workers, log=log)
        log(f"   {name}: {written[name]}")

    info = {"args": vars(args), "written": written, "seconds": round(time.time() - start)}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    log(f"done, output in {out}")


if __name__ == "__main__":
    main()
