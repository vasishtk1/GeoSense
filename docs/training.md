# Training

How the baseline model is trained (Phase 1), and why each choice was made.

## Running it

Open `notebooks/01_train_baseline.ipynb` in Colab on a T4 GPU runtime, with `HF_TOKEN` in the Secrets panel, and run it top to bottom. The notebook:

1. Runs the tests.
2. Does a quick trial run (60 steps, nothing uploaded). The first run also downloads the dataset from `vasishtk1/geosense-data`.
3. Trains the full model, uploading after every epoch.
4. Scores it on the 50,000 test photos.
5. Plots the training curve.
6. Exports the model to TensorFlow.js.

The scripts behind it can also be run directly from the repo root:

```bash
python -m training.train            # add --quick for a trial run, --resume after a disconnect
python -m training.evaluate
python -m training.export --converter /content/tfjs-env/bin/tensorflowjs_converter
```

## What the model is

A **MobileNetV3 Large** pretrained on ImageNet, with its final layer replaced by one output per geocell (951 of them). MobileNet is built for phones, which makes it a good fit for running in a browser: about 3.0 million parameters in the body plus 0.9 million in the new layer.

The model takes a 224 by 224 photo with raw 0 to 255 pixel values and outputs one score per cell. Softmax turns the scores into probabilities. The guess is the center of the most likely cell.

## Two rounds of training

1. **Head only (2 epochs, learning rate 0.001).** The pretrained body is frozen and only the new final layer learns. The new layer starts random, and training the whole network against a random layer would damage the pretrained features.
2. **Fine-tuning (6 epochs, learning rate 0.0001 easing to near zero).** The top 100 of the body's 188 layers are unfrozen (they hold about 95% of its weights, since the later layers are the widest) so their features can shift from ImageNet objects toward things that tell places apart: road markings, plants, architecture, signs. The learning rate is small and shrinks along a cosine curve so those layers move gently.

Batch normalization layers stay frozen in both rounds. Their running statistics were computed on ImageNet and are unreliable to update with these batch sizes.

## Partial credit for nearby cells

A normal classifier is trained with one-hot targets: the right cell gets 100% and every other cell 0%. For geolocation that is too harsh, because a guess in the neighboring cell is nearly right, and a guess on another continent is completely wrong.

Instead, each cell's target falls off with its distance from where the photo was actually taken:

```
target(cell) = softmax(-distance(photo, cell center) / tau)
```

With `tau` = 75 km, nearly all the weight lands on the photo's own cell and its immediate neighbors, and far cells get essentially nothing. This idea comes from PIGEON (Haas et al., 2024), which calls it haversine label smoothing. Passing `--tau-km 0` switches back to one-hot targets, which makes a clean comparison for the results page.

## Augmentation

During training each photo gets:

- a random square crop covering 80 to 100% of its shorter side, scaled to 224 by 224
- small random changes to brightness, contrast and saturation

There are **no horizontal flips** (they swap driving side and mirror text) and **no hue changes** (the color of plants and soil is a clue).

Validation, test and the browser all use the same fixed crop: the largest centered square.

## Surviving disconnects

Free Colab sessions can drop. After every epoch the run folder is uploaded to the private model repo `vasishtk1/geosense-models` under `baseline/`:

```
baseline/
  last.weights.h5     weights after the latest epoch
  best.weights.h5     weights from the epoch with the best validation accuracy
  state.json          epochs done, best epoch, full history and settings
  results/            results.json, predictions.csv, worst_misses.csv
  web_model/          model.json, weight shards, cells.json
```

`python -m training.train --resume` downloads this folder and continues after the last finished epoch.

## Evaluation

The test set is 50,000 photos from the official OpenStreetView-5M test split, never seen in training. Reported numbers:

- percent of guesses within 1, 25, 200, 750 and 2500 km, next to the cell ceiling from `docs/data.md`
- median error in km
- right country (the most common country among training photos in the guessed cell)
- right cell as the first guess, and among the top 5

`worst_misses.csv` lists confident guesses that were more than 2500 km off, for the failure cases on the results page.

## Export for the browser

`training/export.py` saves a TensorFlow SavedModel and converts it with `tensorflowjs_converter` into a graph model with float16 weights, which halves the download with almost no change to the outputs.

The exported model has two outputs: the usual score per cell, and a 7 by 7 map per cell that the website uses for its Grad-CAM overlay (`training/model.py` `with_cam`, explained in `docs/web.md`). `--public` also uploads the web files to the public repo the site loads from and prints the new commit id, which then goes into `web/src/lib/model/download.ts`.

The converter runs in its own Python 3.12 environment, made with `uv`. Installing `tensorflowjs` pulls in an older TensorFlow (2.19) plus packages that clash with each other, and that TensorFlow has no build for Colab's Python 3.13. So the notebook has `uv` create a separate environment with its own Python 3.12 and pins `ydf<0.13` and `setuptools<81` there. (Colab's plain `python -m venv` fails because its Python ships without `ensurepip`.)

The export was checked locally on a small fake dataset: the TensorFlow.js model loaded in Node and its outputs matched the Keras model to within float16 rounding.

## Results

First full run, December 2026, on a Colab T4: 8 epochs (2 head only, 6 fine-tuning), 97 minutes, about 0.46 seconds per batch of 128.

**Test set** (50,000 photos, best weights from epoch 8):

| Within | 1 km | 25 km | 200 km | 750 km | 2500 km |
|---|---|---|---|---|---|
| Model | 0.0% | 1.5% | 19.8% | 40.2% | 61.8% |
| Cell ceiling | 0.0% | 4.8% | 63.3% | 95.7% | 99.7% |

- Median error: 1,300 km
- Right country: 42.9%
- Right cell as the first guess: 19.6%, in the top 5: 38.4%

**Validation accuracy by epoch** (right cell as the first guess):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Train | 7.7% | 13.0% | 20.6% | 24.5% | 27.1% | 29.2% | 30.9% | 31.7% |
| Validation | 12.4% | 15.4% | 21.8% | 24.2% | 25.5% | 26.5% | 27.5% | 27.6% |

What this says:

- **Fine-tuning mattered most.** Validation went from 15.4% to 21.8% in the first epoch after the body was unfrozen, more than both head-only epochs together.
- **No real overfitting.** Train and validation stay within about 4 points, so a longer run or a bigger model has room to help.
- **Validation is higher than test** (27.6% vs 19.6% right cell). The validation photos follow the capped, balanced country mix, while the test set keeps the real-world mix. A likely cause is that the most common test countries are split into many small cells, which are harder to hit, but this has not been checked per country yet.
- **The input pipeline is the bottleneck.** TensorFlow logged that the GPU sat waiting for batches. Colab's 2 CPU cores cannot decode and crop photos fast enough to keep a T4 busy.
