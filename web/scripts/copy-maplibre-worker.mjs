// MapLibre loads its worker from a path relative to its own bundle, which
// breaks once Next.js bundles it. Serve the worker as a static file instead.
import { copyFileSync, mkdirSync } from "node:fs";

const from = new URL("../node_modules/maplibre-gl/dist/maplibre-gl-worker.mjs", import.meta.url);
const toDir = new URL("../public/vendor/", import.meta.url);
mkdirSync(toDir, { recursive: true });
copyFileSync(from, new URL("maplibre-gl-worker.mjs", toDir));
