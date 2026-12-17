# GeoSense

Guess where a photo was taken, privately, in your browser.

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
- **Base model:** MobileNetV3, fine-tuned for geolocation, later distilled from a larger CLIP model
- **Dataset:** OpenStreetView-5M (a subset)
- **In-browser inference:** TensorFlow.js
- **Web app:** Next.js, deployed on Vercel
- **Maps:** MapLibre GL with OpenStreetMap tiles
- **Training compute:** Google Colab or Kaggle GPUs

## Setup

The project is in its early stages. Setup steps will be added here as each part is built.

Prerequisites:

- Python 3.11+
- Node.js 20+
- A Google Colab or Kaggle account for GPU training

```bash
git clone https://github.com/vasishtk1/GeoSense.git
cd GeoSense
```

## Repository layout

```
GeoSense/
  README.md     Project overview (this file)
  CLAUDE.md     Guidelines for AI-assisted development
  docs/         All project documentation
```

Planned folders, added as each phase starts:

```
  data/         Scripts to download and prepare the dataset (data itself is not committed)
  training/     Model training, evaluation and export to TensorFlow.js
  web/          Next.js app that runs the model in the browser
```
