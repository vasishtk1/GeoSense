import "@tensorflow/tfjs-backend-cpu";
import "@tensorflow/tfjs-backend-webgl";
import * as tf from "@tensorflow/tfjs-core";
import { loadGraphModelSync, type GraphModel } from "@tensorflow/tfjs-converter";
import type { ActivationMaps } from "./cam";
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

  /**
   * Run the model on a prepared input. Returns probabilities for every cell
   * and, when the model exports them, the 7 x 7 activation maps. TensorFlow.js
   * does not promise an output order, so the two are told apart by rank.
   */
  async function infer(input: Float32Array): Promise<{ probs: Float32Array; activation: ActivationMaps | null }> {
    if (!graph) throw new Error("The model is not loaded yet.");
    const model = graph;
    // tidy frees every intermediate tensor except the ones returned
    const [probs, cam] = tf.tidy(() => {
      const x = tf.tensor4d(input, [1, INPUT_SIZE, INPUT_SIZE, 3]);
      const out = model.predict(x);
      const outputs = Array.isArray(out) ? out : out instanceof tf.Tensor ? [out] : Object.values(out);
      const logits = outputs.find((t) => t.rank === 2)!;
      const maps = outputs.find((t) => t.rank === 4);
      return maps ? [tf.softmax(logits), maps] : [tf.softmax(logits)];
    }) as [tf.Tensor, tf.Tensor?];
    const [probData, camData] = await Promise.all([probs.data(), cam ? cam.data() : null]);
    probs.dispose();
    cam?.dispose();
    return {
      probs: probData as Float32Array,
      activation: camData
        ? { values: camData as Float32Array, numCells: cells.length, probs: probData as Float32Array }
        : null,
    };
  }

  async function run(input: Float32Array): Promise<Float32Array> {
    return (await infer(input)).probs;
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
        Object.assign(window, { __geosense: { run, infer, prepare } });
      }
    },

    async predict(image: ImageBitmap): Promise<Prediction> {
      const start = performance.now();
      const { probs, activation } = await infer(prepare(image));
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
        activation,
        elapsedMs,
      };
    },
  };
}
