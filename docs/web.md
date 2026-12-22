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

**Where it comes from.** The converted TensorFlow.js files (with the activation map output added in December 2026) live in a public Hugging Face repo, [vasishtk1/geosense-mobilenetv3](https://huggingface.co/vasishtk1/geosense-mobilenetv3): `model.json`, two weight shards and `cells.json`, about 8 MB in all. Weights are not committed to git. The training data, checkpoints and results stay in private repos.

**Loading.** `src/lib/model/download.ts` fetches the files from a URL pinned to one commit of that repo, so uploading a new model never changes what a deployed site loads. Download progress is reported in bytes and shown above the upload area. Because a pinned file can never change, the files are kept in the browser's Cache Storage and later visits make no requests for them. The download starts as soon as the page opens, and TensorFlow.js itself is loaded with a dynamic import so it does not slow the first paint.

**Running.** TensorFlow.js uses the GPU through WebGL when it can and falls back to the CPU. One warm-up run happens right after loading, because the first run compiles GPU programs and is slow.

**Photo preparation.** `src/lib/model/preprocess.ts` repeats what training did: take the largest centered square, shrink it to 256 by 256 and then to 224 by 224, and pass RGB values from 0 to 255. Any other preparation would not fail loudly. The model would just quietly do worse.

**Region names.** `src/lib/model/cells.ts` names each cell by its country, using the browser's built-in country names, plus a direction within the country when the country has at least 6 cells ("Southwestern Thailand"). Directions are taken by rank among the country's own cells, so a far-off piece of a country, like Alaska, does not skew them.

## Not confident warning

Results show a "Not confident" note when less than 20% of the model's probability lies within 750 km of its top guess (`src/lib/model/confidence.ts`).

The top cell's own probability is not used, because it is a poor measure. Cells are small and the model was trained to spread credit over neighbors, so a sure guess often looks like several nearby cells at 8% each. The Japan example has a top cell of 8.4% but 98.5% of its probability within 750 km, and its top guess is 12 km off. Summing over an area asks the real question: how sure is the model about this part of the world?

Checked in December 2026:

| Photo | Top cell | Within 750 km | Warning |
|---|---|---|---|
| Brazil example | 84.5% | 91.7% | no |
| Japan example | 8.4% | 98.5% | no |
| Thailand example | 25.3% | 43.4% | no |
| Norway example | 4.2% | 22.8% | no |
| Plain gray image | 1.7% | 3.8% | yes |
| Smooth gradient | 1.7% | 4.7% | yes |
| Random noise | 4.0% | 12.6% | yes |
| Simple drawn indoor scene | 1.7% | 1.8% | yes |
| Simple drawn face | 2.9% | 24.7% | no |

The drawn face slipped through, and the Norway example (right country) sits just above the line, so a higher threshold would start flagging good guesses. Real selfies are still to be checked.

## What the model looked at (Grad-CAM)

After a guess, the photo preview shows which parts of it pushed the model toward the top guess. Hovering another guess in the list shows the map for that guess, and "Hide focus" turns it off.

**How it is computed.** The model's body turns the photo into a 7 by 7 grid of 960 features, which is averaged and scored by one final dense layer. The exported model (`training/model.py` `with_cam`) also applies that dense layer to each grid square before averaging, so it returns a 7 by 7 score map for every cell alongside the normal output. Averaging and the dense layer are both linear, so the average of the map is exactly the model's score, which a unit test checks.

The browser (`src/lib/model/cam.ts`) then compares each square's score for the chosen cell with the probability-weighted average over all cells, keeps positive values and scales to 0 to 1. That is exactly Grad-CAM taken on the cell's log probability: for this model shape, the gradient of log p for a cell is that cell's weights minus the probability-weighted average of all cells' weights, so no gradient computation is needed in the browser.

Explaining the log probability instead of the raw score matters. The raw score map also lights up features that raise every cell at once, such as "this is a paved road", and on the Norway example it covered almost the whole photo. The log probability version only shows what favors this cell over the others: the orange center line in the Japan example, the double yellow line in Brazil, power poles and a palm tree in Thailand.

**What it is not.** The grid is 7 by 7, so it points at areas of the photo, not exact objects. It shows what raised the score, not proof that the model understands a sign or a plant. The model only sees the centered square of the photo, so the cropped-off sides are faded.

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
  src/app/results/        The results page
  src/components/
    GeoSense.tsx          Page state: current photo, prediction, hovered guess, model loading
    ModelStatus.tsx       Download progress, ready state, retry
    FocusOverlay.tsx      Draws an activation map over the photo
    PhotoInput.tsx        Drag and drop, file picker, paste
    Examples.tsx          Example photo picker
    Results.tsx           Top 5 list and, for examples, the true location and error
    MapView.tsx           Globe, probability heatmap, numbered pins, error line
    results/              Results page charts and the model comparison table
  src/lib/
    geo.ts                Distance, coordinate formatting, great-circle lines
    results.ts            Test numbers shown on the results page
    site.ts               Repo and docs links
    examples.ts           Example photos and their true locations
    model/types.ts        The GeoModel interface the UI depends on
    model/download.ts     Fetches the model files with progress and caching
    model/preprocess.ts   Prepares a photo exactly like training did
    model/cells.ts        Names each geocell
    model/confidence.ts   Share of probability near the top guess, for the warning
    model/cam.ts          Activation maps (Grad-CAM) for any guess
    model/geosense.ts     The TensorFlow.js model
    model/index.ts        Loads the model once and reports loading progress
```

## Results page

`/results` shows how accurate the live model is on the 50,000 test photos: headline numbers, a chart of guesses within each distance against the best possible with these regions, the comparison with the CLIP teacher and the distilled model, the training curve, and known limits.

The numbers live in `src/lib/results.ts`, copied by hand from the evaluation output. When the site switches models, update that file in the same commit as the new revision in `download.ts`.

The charts are hand-written HTML and SVG rather than a chart library, styled with the same tokens as the rest of the site. Each has a hover readout, works with the keyboard and has a "Show as a table" view, so no value is only reachable by hovering.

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
- Vercel Web Analytics counts page views (page, referrer, country, device type). It uses no cookies, and nothing about the photo or the guesses is sent. Nothing is sent in local development.
- To keep your own visits out of the counts, open the site once with `?analytics=off` (for example `https://geo-sense-two.vercel.app/?analytics=off`) in each browser you use. That browser is remembered until `?analytics=on` or clearing site data (`src/components/SiteAnalytics.tsx`).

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
