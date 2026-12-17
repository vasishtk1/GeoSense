import { createPlaceholderModel } from "./placeholder";
import type { GeoModel } from "./types";

export type { Cell, GeoModel, Guess, Prediction } from "./types";

let model: GeoModel | null = null;

/** The model the app uses. Swap in the TensorFlow.js model here in Phase 2. */
export async function getModel(): Promise<GeoModel> {
  if (!model) {
    model = createPlaceholderModel();
    await model.load();
  }
  return model;
}
