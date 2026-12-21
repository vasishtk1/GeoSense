/**
 * Class activation maps: which parts of the photo pushed the model toward a cell.
 *
 * The model's body turns the photo into a 7 by 7 grid of features, one square
 * per 32 by 32 patch of the 224 by 224 input. The exported model also scores
 * every square separately for every cell (see training/model.py with_cam), so
 * the map for a cell is just that cell's 49 scores. No gradients are needed:
 * the model ends in average pooling plus one dense layer, and for that shape
 * Grad-CAM gives the same map up to a constant.
 */

export const CAM_SIZE = 7;

/** Raw maps for every cell, laid out [row][col][cell] as the model returns them. */
export type ActivationMaps = { values: Float32Array; numCells: number };

/**
 * The 7 by 7 map for one cell, scaled to 0 to 1 (row by row).
 *
 * Each cell's scores include a constant offset (its bias), so the absolute
 * numbers are not comparable between cells. Scaling from the photo's lowest
 * square to its highest keeps what matters: which parts pushed hardest.
 */
export function mapForCell({ values, numCells }: ActivationMaps, cell: number): Float32Array {
  const n = CAM_SIZE * CAM_SIZE;
  const out = new Float32Array(n);
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = values[i * numCells + cell];
    out[i] = v;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const range = hi - lo || 1;
  for (let i = 0; i < n; i++) out[i] = (out[i] - lo) / range;
  return out;
}
