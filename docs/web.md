# Web app

The web app lives in `web/`. It is a Next.js app that runs the model in the browser and shows its guesses on a globe.

## Running it

```bash
cd web
npm install
npm run dev
```

Then open http://localhost:3000. `npm run build` makes a production build.

## The model

The app runs the Phase 1 baseline: a fine-tuned MobileNetV3 that picks one of 951 geocells (see `docs/training.md`). On the test set it names the right country 42.9% of the time and lands within 750 km 40.2% of the time.

**Where it comes from.** The converted TensorFlow.js files live in a public Hugging Face repo, [vasishtk1/geosense-mobilenetv3](https://huggingface.co/vasishtk1/geosense-mobilenetv3): `model.json`, two weight shards and `cells.json`, about 8 MB in all. Weights are not committed to git. The training data, checkpoints and results stay in private repos.

**Loading.** `src/lib/model/download.ts` fetches the files from a URL pinned to one commit of that repo, so uploading a new model never changes what a deployed site loads. Download progress is reported in bytes and shown above the upload area. Because a pinned file can never change, the files are kept in the browser's Cache Storage and later visits make no requests for them. The download starts as soon as the page opens, and TensorFlow.js itself is loaded with a dynamic import so it does not slow the first paint.

**Running.** TensorFlow.js uses the GPU through WebGL when it can and falls back to the CPU. One warm-up run happens right after loading, because the first run compiles GPU programs and is slow.

**Photo preparation.** `src/lib/model/preprocess.ts` repeats what training did: take the largest centered square, shrink it to 256 by 256 and then to 224 by 224, and pass RGB values from 0 to 255. Any other preparation would not fail loudly. The model would just quietly do worse.

**Region names.** `src/lib/model/cells.ts` names each cell by its country, using the browser's built-in country names, plus a direction within the country when the country has at least 6 cells ("Southwestern Thailand"). Directions are taken by rank among the country's own cells, so a far-off piece of a country, like Alaska, does not skew them.

## Checking the photo preparation

`scripts/parity/` checks that the browser prepares photos the way training did:

```bash
# from the repo root, with TensorFlow installed
python web/scripts/parity/reference.py web/public/examples /tmp/parity

# from web/, with npm run dev running
npm run parity -- /tmp/parity
```

`reference.py` prepares each example photo with the Python training code. `check.mjs` opens the app in Chrome, prepares the same photos in the browser, runs the model on both versions and compares.

Results for the four examples (December 2026):

| Photo | Average pixel difference (0 to 255) | Same top guess | Top 5 overlap |
|---|---|---|---|
| Brazil | 1.84 | yes | 4 of 5 |
| Japan | 2.17 | yes | 3 of 5 |
| Norway | 1.93 | no | 4 of 5 |
| Thailand | 3.61 | no | 5 of 5 |

An exact match is impossible. Training stored every photo as a re-compressed JPEG, and that step alone moves values by 1.3 to 1.9 levels. Of the browser resizing methods tried, the two-step one used here came closest. The top guess changes on Norway and Thailand because the model is torn between nearby cells there (for Thailand, 26% vs 21%). The same two photos change their top guess between two Python versions that differ only by the JPEG re-compression, so the difference comes from the model's sensitivity, not from the browser.

## How it is organized

```
web/
  public/examples/        Four example photos from the OpenStreetView-5M test set
  scripts/                Build helper that copies the MapLibre worker into public/vendor
  scripts/parity/         Check that browser photo preparation matches training
  src/app/                Root layout, global styles, page, icon
  src/components/
    GeoSense.tsx          Page state: current photo, prediction, hovered guess, model loading
    ModelStatus.tsx       Download progress, ready state, retry
    PhotoInput.tsx        Drag and drop, file picker, paste
    Examples.tsx          Example photo picker
    Results.tsx           Top 5 list and, for examples, the true location and error
    MapView.tsx           Globe, probability heatmap, numbered pins, error line
  src/lib/
    geo.ts                Distance, coordinate formatting, great-circle lines
    examples.ts           Example photos and their true locations
    model/types.ts        The GeoModel interface the UI depends on
    model/download.ts     Fetches the model files with progress and caching
    model/preprocess.ts   Prepares a photo exactly like training did
    model/cells.ts        Names each geocell
    model/geosense.ts     The TensorFlow.js model
    model/index.ts        Loads the model once and reports loading progress
```

## Swapping models

The UI only talks to the `GeoModel` interface in `src/lib/model/types.ts`:

```ts
interface GeoModel {
  readonly name: string;
  load(): Promise<void>;
  predict(image: ImageBitmap): Promise<Prediction>;
}
```

Until Phase 2 the app ran a placeholder that implemented the same interface, so the whole interface was built before training finished. The Phase 3 distilled model will replace the current one the same way: upload it to the public repo, then update the pinned revision in `download.ts`.

## Privacy

- The photo is read with `createImageBitmap` and never sent anywhere. There is no server code.
- The model is downloaded once from Hugging Face. That request is the same for every visitor and says nothing about the photo.
- Map tiles come from OpenFreeMap. Like any web map, tile requests show which area of the map is being viewed, but never the photo.

## Design notes

- **Map first.** The map fills the screen and a single side panel holds everything else. On narrow screens the map sits on top and the panel scrolls below it.
- **Type:** IBM Plex Sans for text and IBM Plex Mono for numbers (coordinates, percentages, timings), loaded with `next/font` so no request goes to Google at runtime.
- **Color:** warm paper and ink neutrals with one accent (vermilion) reserved for the top guess and the heatmap. The basemap is muted and labels are in English so the prediction is the loudest thing on screen.
- **Pins and list are linked:** hovering a guess in the list highlights its pin, and the reverse.
- **MapLibre worker:** MapLibre 6 loads its worker from a path relative to its own bundle, which breaks after bundling. `scripts/copy-maplibre-worker.mjs` copies the worker into `public/vendor/` before `dev` and `build`, and the map points to it with `setWorkerUrl`.

## Deploying

On Vercel, import the GitHub repo and set the project's root directory to `web`. No environment variables are needed.

## Credits

- Example photos: [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), CC BY-SA 4.0.
- Map: [OpenFreeMap](https://openfreemap.org), [OpenMapTiles](https://openmaptiles.org), data from [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.
