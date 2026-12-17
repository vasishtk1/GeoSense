# Web app

The web app lives in `web/`. It is a Next.js app that runs the model in the browser and shows its guesses on a globe.

## Running it

```bash
cd web
npm install
npm run dev
```

Then open http://localhost:3000. `npm run build` makes a production build.

## Current state

The app runs a **placeholder model** until the trained model is ready (Phase 2). The page says so in a notice above the upload area.

The placeholder ignores what the photo shows. It hashes a 16 by 16 thumbnail of the photo to pick a region, then spreads probability over nearby cells. So the same photo always gets the same answer, and the output has the shape of a real prediction: a confident area that fades with distance. That lets the whole interface be built and tested before training finishes.

## How it is organized

```
web/
  public/examples/        Four example photos from the OpenStreetView-5M test set
  scripts/                Build helper that copies the MapLibre worker into public/vendor
  src/app/                Root layout, global styles, page, icon
  src/components/
    GeoSense.tsx          Page state: current photo, prediction, hovered guess
    PhotoInput.tsx        Drag and drop, file picker, paste
    Examples.tsx          Example photo picker
    Results.tsx           Top 5 list and, for examples, the true location and error
    MapView.tsx           Globe, probability heatmap, numbered pins, error line
  src/lib/
    geo.ts                Distance, coordinate formatting, great-circle lines
    examples.ts           Example photos and their true locations
    model/types.ts        The GeoModel interface the UI depends on
    model/placeholder.ts  The placeholder model
    model/index.ts        Chooses which model the app uses
```

## Swapping in the real model

The UI only talks to the `GeoModel` interface in `src/lib/model/types.ts`:

```ts
interface GeoModel {
  readonly name: string;
  readonly isPlaceholder: boolean;
  load(): Promise<void>;
  predict(image: ImageBitmap): Promise<Prediction>;
}
```

In Phase 2, a TensorFlow.js model implements the same interface and `getModel()` in `src/lib/model/index.ts` returns it instead. Its cells will come from `geocells.csv` produced by the data pipeline. No UI code changes.

## Privacy

- The photo is read with `createImageBitmap` and never sent anywhere. There is no server code.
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
