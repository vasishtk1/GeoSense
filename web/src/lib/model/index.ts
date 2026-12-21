import type { GeoModel } from "./types";

export type { Cell, GeoModel, Guess, Prediction } from "./types";

/** Where the model is in loading, for the status line. Sizes in bytes. */
export type LoadState =
  | { phase: "idle" }
  | { phase: "downloading"; loaded: number; total: number }
  | { phase: "starting"; total: number }
  | { phase: "ready"; total: number; backend: string }
  | { phase: "error" };

let state: LoadState = { phase: "idle" };
const listeners = new Set<(s: LoadState) => void>();

function setState(next: LoadState) {
  state = next;
  listeners.forEach((fn) => fn(state));
}

/** Follow loading progress. Returns a function that stops listening. */
export function subscribeToLoad(fn: (s: LoadState) => void): () => void {
  listeners.add(fn);
  fn(state);
  return () => listeners.delete(fn);
}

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
      setState({ phase: "downloading", loaded: 0, total: 0 });
      const { createTfjsModel } = await import("./geosense");
      let total = 0;
      const model = createTfjsModel((p) => {
        total = p.total;
        if (p.total && p.loaded >= p.total) setState({ phase: "starting", total });
        else setState({ phase: "downloading", ...p });
      });
      await model.load();
      setState({ phase: "ready", total, backend: model.backend });
      return model;
    })();
    // let a failed load (say, a dropped connection) be retried
    loading.catch(() => {
      loading = null;
      setState({ phase: "error" });
    });
  }
  return loading;
}
