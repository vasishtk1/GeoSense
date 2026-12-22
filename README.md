# GeoSense

[![CI](https://github.com/vasishtk1/GeoSense/actions/workflows/ci.yml/badge.svg)](https://github.com/vasishtk1/GeoSense/actions/workflows/ci.yml)

Guess where a photo was taken, privately, in your browser.

**Live demo:** https://geo-sense-two.vercel.app

## About

Upload a photo and GeoSense predicts where in the world it was taken. It shows its top guesses on a map and highlights the parts of the image that drove the prediction.

The model runs entirely in the browser with TensorFlow.js. Your photo is never uploaded to a server.

Features:

- Top 5 location guesses with a probability heatmap on the map
- Grad-CAM heatmap showing which parts of the photo mattered
- A warning when the model is not confident about any one area
- A [results page](https://geo-sense-two.vercel.app/results) with accuracy at each distance and a comparison with a much bigger model

Planned:

- Similar photos from the training set and where they were taken
- A mode where you guess a photo's location and compete with the model
- Opt-in contributions: drop a pin to label your own photo, stored only as an embedding and a city-level location

## How it works

![Architecture: the model is trained offline on Colab, then runs in the browser](docs/architecture.svg)

Training happens offline. A pretrained MobileNetV3 is fine-tuned on 200,000 street photos from OpenStreetView-5M to pick which of 951 map regions a photo comes from, then converted to TensorFlow.js (8 MB). The site is a static Next.js page: the browser downloads the model once, crops the photo to the 224 by 224 square the model expects and runs it on the GPU with WebGL. The top guesses go on the map, and a Grad-CAM overlay shows which parts of the photo pushed the model toward each guess.

## Results

Measured on 50,000 test photos the model never saw during training. Each guess is the center of one of 951 regions, so even a perfect pick can be tens of kilometers off; the second row is that ceiling.

| Guesses within | 25 km | 200 km | 750 km | 2,500 km |
|---|---|---|---|---|
| GeoSense (8 MB, runs in the browser) | 1.5% | 19.8% | 40.2% | 61.8% |
| Best possible with 951 regions | 4.8% | 63.3% | 95.7% | 99.7% |
| CLIP ViT-L/14 teacher (about 600 MB) | 1.9% | 25.2% | 56.5% | 80.2% |

Median error is 1,300 km and the right country comes first 42.9% of the time. A first attempt at distilling CLIP into the small model came out about even (`docs/distillation.md`). Charts and the training curve are on the [results page](https://geo-sense-two.vercel.app/results).

## Tech stack

- **Model training:** Python, TensorFlow / Keras
- **Base model:** MobileNetV3, fine-tuned for geolocation
- **Distillation teacher:** CLIP ViT-L/14 (PyTorch, used only during training)
- **Dataset:** OpenStreetView-5M (a subset)
- **In-browser inference:** TensorFlow.js (WebGL, with a CPU fallback)
- **Model hosting:** a public Hugging Face repo for the browser model, private ones for data and checkpoints
- **Web app:** Next.js, deployed on Vercel
- **Maps:** MapLibre GL with OpenStreetMap tiles
- **Training compute:** Google Colab, with processed data stored in a private Hugging Face dataset

## Setup

Heavy work (data preparation and training) runs in Google Colab, so nothing large is stored locally.

Prerequisites:

- A Google account for Colab
- A Hugging Face account, with a write token saved in Colab's Secrets panel as `HF_TOKEN`
- Python 3.11+ to run the tests locally (optional)
- Node.js 20+ for the web app

```bash
git clone https://github.com/vasishtk1/GeoSense.git
cd GeoSense
pip install -r requirements.txt
python -m pytest -q
```

To build the dataset, open `notebooks/00_prepare_data.ipynb` in Colab and run it top to bottom. See `docs/data.md` for details.

To train the model, open `notebooks/01_train_baseline.ipynb` on a GPU runtime and run it top to bottom. See `docs/training.md`. The distillation experiment uses `02_teacher.ipynb` and `03_distill.ipynb`, see `docs/distillation.md`.

To run the web app locally:

```bash
cd web
npm install
npm run dev
```

The web app downloads the trained model (about 8 MB) from a public Hugging Face repo the first time it opens, then runs it in the browser. See `docs/web.md`.

## Repository layout

```
GeoSense/
  README.md          Project overview (this file)
  CLAUDE.md          Guidelines for AI-assisted development
  requirements.txt   Python dependencies for data preparation, training and tests
  data/              Dataset pipeline: download, sampling, geocells, resizing, TFRecords
  training/          Model training, evaluation and export to TensorFlow.js
  notebooks/         Colab notebooks that run the pipeline and training
  tests/             Unit tests for the data pipeline and training code
  web/               Next.js app that runs the model in the browser
  docs/              All project documentation
  .github/           CI: Python tests, web lint and build on every push
```

