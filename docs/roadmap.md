# Roadmap

GeoSense is built in phases. Each phase produces something that works on its own.

## Phase 0: Data

- Download a subset of OpenStreetView-5M (roughly 200k to 500k images).
- Divide the world into map regions (geocells) by clustering photo locations, so dense areas get more regions.
- Split into train, validation and test sets.

## Phase 1: Baseline model

- Fine-tune a pretrained MobileNetV3 to classify which region a photo comes from.
- Round 1: freeze the pretrained body and train only the new final layer.
- Round 2: unfreeze the top layers and train gently with a small learning rate.
- Evaluate with distance on the globe: percent of guesses within 1, 25, 200, 750 and 2500 km.
- Train on Colab GPUs.

## Phase 2: Web MVP

- Next.js app on Vercel with the model converted to TensorFlow.js.
- Upload a photo, see the top 5 guesses and a heatmap on the map.
- Include preloaded example photos.
- Deploy at the end of this phase.

## Phase 3: Depth

- Distillation: fine-tune a large CLIP teacher, then train the small MobileNet student to copy it. Report the accuracy and size trade-off. First run done in December 2026: the student came out about even with the baseline, see `docs/distillation.md`.
- Grad-CAM explanation overlay, computed in the browser. Done in December 2026, along with a warning when the model is not confident.
- Similar images: a compressed embedding index plus thumbnails fetched by ID.
- Results tab: accuracy charts, teacher vs student, failure cases.

## Phase 4: Interactive features

- You vs the model: guess a test photo's location on the map, then compare.
- Opt-in contribute mode: the user drops a pin to label their own photo. Only the embedding and a city-level location are sent to a serverless function and stored. Contributions grow the similar images index without retraining.

## Phase 5: Polish

- README with an architecture diagram, demo GIF and accuracy numbers.
- Optional write-up on distillation results or the privacy design.
