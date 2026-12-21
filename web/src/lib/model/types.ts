import type { LatLon } from "../geo";
import type { ActivationMaps } from "./cam";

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
  /** Share of probability within a few hundred km of the top guess, 0 to 1. */
  areaConfidence: number;
  /** Which parts of the photo pushed toward each cell, if the model exports them. */
  activation: ActivationMaps | null;
  /** Time spent running the model on this device. */
  elapsedMs: number;
};

/**
 * What the UI needs from a model. Anything that implements this, such as a
 * future distilled model, can be swapped in without touching UI code.
 */
export interface GeoModel {
  readonly name: string;
  load(): Promise<void>;
  predict(image: ImageBitmap): Promise<Prediction>;
}
