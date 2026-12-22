# GeoSense

[![CI](https://github.com/vasishtk1/GeoSense/actions/workflows/ci.yml/badge.svg)](https://github.com/vasishtk1/GeoSense/actions/workflows/ci.yml)

Guess where a photo was taken, privately, in your browser.

**Live demo:** https://geo-sense-two.vercel.app

## About

Upload a photo and GeoSense predicts where in the world it was taken. It shows its top guesses on a map, highlights the parts of the image that drove the prediction, and finds similar photos with known locations.

The model runs entirely in the browser with TensorFlow.js. Your photo is never uploaded to a server.

Planned features:

- Top 5 location guesses with a probability heatmap on the map
- Explanation heatmap (Grad-CAM) showing which parts of the photo mattered
- Similar photos from the training set and where they were taken
- A mode where you guess a photo's location and compete with the model
- A results page with accuracy at different distance levels and failure cases
- Opt-in contributions: drop a pin to label your own photo, stored only as an embedding and a city-level location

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

