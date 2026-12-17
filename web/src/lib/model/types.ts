import type { LatLon } from "../geo";

/** One of the map regions the model chooses between. */
export type Cell = LatLon & {
  id: number;
  /** Human-readable name, e.g. "Toyooka, Japan". */
  place: string;
};

export type Guess = { cell: Cell; probability: number };

export type Prediction = {
  /** Highest-probability cells, best first. */
  guesses: Guess[];
  /** Every cell with non-trivial probability, for the heatmap. */
  distribution: Guess[];
  /** Time spent running the model on this device. */
  elapsedMs: number;
};

/**
 * What the UI needs from a model. The placeholder and the real TensorFlow.js
 * model both implement this, so swapping one for the other touches no UI code.
 */
export interface GeoModel {
  readonly name: string;
  readonly isPlaceholder: boolean;
  load(): Promise<void>;
  predict(image: ImageBitmap): Promise<Prediction>;
}
