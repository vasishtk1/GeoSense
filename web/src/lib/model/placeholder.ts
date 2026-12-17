import { haversineKm } from "../geo";
import { PLACEHOLDER_CELLS } from "./placeholderCells";
import type { GeoModel, Guess, Prediction } from "./types";

const TOP_K = 5;
const MIN_PROBABILITY = 0.002;

/** Small, fast, seedable random number generator. */
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Hash a 16x16 thumbnail so the same photo always gets the same answer. */
function fingerprint(image: ImageBitmap): number {
  const canvas = new OffscreenCanvas(16, 16);
  const ctx = canvas.getContext("2d");
  if (!ctx) return 1;
  ctx.drawImage(image, 0, 0, 16, 16);
  const pixels = ctx.getImageData(0, 0, 16, 16).data;
  let hash = 0x811c9dc5;
  for (let i = 0; i < pixels.length; i++) {
    hash ^= pixels[i];
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/**
 * Stand-in for the trained model while it is being built.
 *
 * It ignores what the photo shows. It picks a region from the photo's
 * fingerprint and spreads probability over nearby cells, so the output has
 * the same shape as a real prediction: a confident area that fades with
 * distance, plus some noise.
 */
export function createPlaceholderModel(): GeoModel {
  return {
    name: "Placeholder",
    isPlaceholder: true,

    async load() {},

    async predict(image: ImageBitmap): Promise<Prediction> {
      const start = performance.now();
      const random = mulberry32(fingerprint(image));
      const anchor = PLACEHOLDER_CELLS[Math.floor(random() * PLACEHOLDER_CELLS.length)];
      const spreadKm = 600 + random() * 1400;

      const logits = PLACEHOLDER_CELLS.map(
        (cell) => -haversineKm(anchor, cell) / spreadKm + random() * 0.9,
      );
      const max = Math.max(...logits);
      const weights = logits.map((l) => Math.exp((l - max) / 0.45));
      const total = weights.reduce((sum, w) => sum + w, 0);

      const distribution: Guess[] = PLACEHOLDER_CELLS.map((cell, i) => ({
        cell,
        probability: weights[i] / total,
      }))
        .filter((g) => g.probability >= MIN_PROBABILITY)
        .sort((a, b) => b.probability - a.probability);

      return {
        guesses: distribution.slice(0, TOP_K),
        distribution,
        elapsedMs: performance.now() - start,
      };
    },
  };
}
