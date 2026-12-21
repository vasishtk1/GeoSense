import "@tensorflow/tfjs-backend-cpu";
import "@tensorflow/tfjs-backend-webgl";
import * as tf from "@tensorflow/tfjs-core";
import { loadGraphModelSync, type GraphModel } from "@tensorflow/tfjs-converter";
import { parseCells } from "./cells";
import { areaConfidence } from "./confidence";
import { downloadModel, type Progress } from "./download";
import { INPUT_SIZE, prepare } from "./preprocess";
import type { Cell, GeoModel, Guess, Prediction } from "./types";

const TOP_K = 5;
/** Cells below this probability are left off the heatmap. */
const MIN_PROBABILITY = 0.001;

/** Prefer the GPU through WebGL, fall back to plain JavaScript. */
async function pickBackend(): Promise<string> {
  for (const name of ["webgl", "cpu"]) {
    try {
      if (await tf.setBackend(name)) {
        await tf.ready();
        return name;
      }
    } catch {
      // try the next one
    }
  }
  throw new Error("No TensorFlow.js backend is available in this browser.");
}

export type TfjsGeoModel = GeoModel & {
  /** Probabilities for every cell, from an already prepared 224 x 224 x 3 input. */
  run(input: Float32Array): Promise<Float32Array>;
  readonly backend: string;
};

/**
 * The trained MobileNetV3 geocell classifier, running in the browser.
 *
 * Input: one photo, prepared exactly like training (see preprocess.ts).
 * Output: one score per geocell; softmax turns them into probabilities.
 */
export function createTfjsModel(onProgress: (p: Progress) => void = () => {}): TfjsGeoModel {
  let graph: GraphModel<tf.io.IOHandlerSync> | null = null;
  let cells: Cell[] = [];
  let backend = "";

  async function run(input: Float32Array): Promise<Float32Array> {
    if (!graph) throw new Error("The model is not loaded yet.");
    const model = graph;
    const probs = tf.tidy(() => {
      const x = tf.tensor4d(input, [1, INPUT_SIZE, INPUT_SIZE, 3]);
      const logits = model.predict(x) as tf.Tensor;
      return tf.softmax(logits);
    });
    const data = (await probs.data()) as Float32Array;
    probs.dispose();
    return data;
  }

  return {
    get name() {
      return backend === "webgl" ? "MobileNetV3, GPU" : "MobileNetV3, CPU";
    },
    get backend() {
      return backend;
    },
    run,

    async load() {
      if (graph) return;
      const [files, picked] = await Promise.all([downloadModel(onProgress), pickBackend()]);
      backend = picked;
      cells = parseCells(files.cellsJson);
      graph = loadGraphModelSync([files.modelJson as tf.io.ModelJSON, files.weights]);
      // The first run compiles GPU programs and is slow; do it now, not on the user's photo.
      await run(new Float32Array(INPUT_SIZE * INPUT_SIZE * 3));
      // Hook for scripts/parity/check.mjs. Stripped from production builds.
      if (process.env.NODE_ENV === "development") {
        Object.assign(window, { __geosense: { run, prepare } });
      }
    },

    async predict(image: ImageBitmap): Promise<Prediction> {
      const start = performance.now();
      const probs = await run(prepare(image));
      const elapsedMs = performance.now() - start;

      const distribution: Guess[] = [];
      probs.forEach((p, i) => {
        if (p >= MIN_PROBABILITY) distribution.push({ cell: cells[i], probability: p });
      });
      distribution.sort((a, b) => b.probability - a.probability);

      return {
        guesses: distribution.slice(0, TOP_K),
        distribution,
        areaConfidence: areaConfidence(distribution),
        elapsedMs,
      };
    },
  };
}
