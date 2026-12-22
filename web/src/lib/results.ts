/**
 * Test results shown on /results, copied from the December 2026 evaluation
 * runs (training/evaluate.py; see docs/training.md and docs/distillation.md).
 * Update these by hand when the site switches models.
 */

export const TEST_PHOTOS = 50_000;
export const NUM_CELLS = 951;

/** Percent of first guesses within each distance, and the best possible with these cells. */
export type DistanceLevel = { km: number; model: number; ceiling: number };

export const DISTANCE: DistanceLevel[] = [
  { km: 1, model: 0.0, ceiling: 0.0 },
  { km: 25, model: 1.5, ceiling: 4.8 },
  { km: 200, model: 19.8, ceiling: 63.3 },
  { km: 750, model: 40.2, ceiling: 95.7 },
  { km: 2500, model: 61.8, ceiling: 99.7 },
];

export const HEADLINE = {
  medianKm: 1300,
  countryPct: 42.9,
  within750Pct: 40.2,
  sizeMb: 7.8,
};

export type ModelRow = {
  name: string;
  note: string;
  size: string;
  medianKm: number;
  within200: number;
  within750: number;
  within2500: number;
  country: number;
  live?: boolean;
};

export const MODELS: ModelRow[] = [
  {
    name: "MobileNetV3",
    note: "Runs on this site",
    size: "7.8 MB",
    medianKm: 1300,
    within200: 19.8,
    within750: 40.2,
    within2500: 61.8,
    country: 42.9,
    live: true,
  },
  {
    name: "MobileNetV3, distilled",
    note: "Same size, trained to copy CLIP",
    size: "7.8 MB",
    medianKm: 1252,
    within200: 17.9,
    within750: 40.0,
    within2500: 64.0,
    country: 43.1,
  },
  {
    name: "CLIP ViT-L/14",
    note: "The teacher, too big for a browser",
    size: "~600 MB",
    medianKm: 573,
    within200: 25.2,
    within750: 56.5,
    within2500: 80.2,
    country: 58.3,
  },
];

/** Right cell as the first guess, per epoch of the run on this site. */
export type Epoch = { epoch: number; train: number; val: number };

export const EPOCHS: Epoch[] = [
  { epoch: 1, train: 7.7, val: 12.4 },
  { epoch: 2, train: 13.0, val: 15.4 },
  { epoch: 3, train: 20.6, val: 21.8 },
  { epoch: 4, train: 24.5, val: 24.2 },
  { epoch: 5, train: 27.1, val: 25.5 },
  { epoch: 6, train: 29.2, val: 26.5 },
  { epoch: 7, train: 30.9, val: 27.5 },
  { epoch: 8, train: 31.7, val: 27.6 },
];

/** Epochs 1 and 2 trained only the new last layer; fine-tuning started at epoch 3. */
export const FINETUNE_FROM = 3;

export function formatKm(km: number) {
  return `${km.toLocaleString("en-US")} km`;
}

export function formatPct(pct: number) {
  return `${pct.toFixed(1)}%`;
}
