import type { GeoModel } from "./types";

export type { Cell, GeoModel, Guess, Prediction } from "./types";

let loading: Promise<GeoModel> | null = null;

/**
 * The model the app uses, loaded once and shared.
 *
 * TensorFlow.js is imported only when the model is first needed, so it does
 * not slow down the first paint of the page.
 */
export function getModel(): Promise<GeoModel> {
  if (!loading) {
    loading = (async () => {
      const { createTfjsModel } = await import("./geosense");
      const model = createTfjsModel();
      await model.load();
      return model;
    })();
    // let a failed load (say, a dropped connection) be retried
    loading.catch(() => {
      loading = null;
    });
  }
  return loading;
}
