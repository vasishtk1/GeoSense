/**
 * Class activation maps: which parts of the photo pushed the model toward a cell.
 *
 * The model's body turns the photo into a 7 by 7 grid of features, one square
 * per 32 by 32 patch of the 224 by 224 input. The exported model also scores
 * every square separately for every cell (see training/model.py with_cam), so
 * cam[square][cell] is how much that square adds to that cell's score.
 */

export const CAM_SIZE = 7;

/** Raw maps for every cell, laid out [row][col][cell], plus the probabilities. */
export type ActivationMaps = { values: Float32Array; numCells: number; probs: Float32Array };

/**
 * The 7 by 7 map for one cell, scaled to 0 to 1 (row by row).
 *
 * A cell's raw map also lights up features that raise every cell's score at
 * once ("this is a paved road"), which says nothing about where the photo is.
 * So each square's score is compared with the probability-weighted average
 * over all cells:
 *
 *   map[square] = cam[square][cell] - sum over cells j of p[j] * cam[square][j]
 *
 * This is exactly Grad-CAM taken on the cell's log probability instead of its
 * raw score: for a model ending in average pooling plus one dense layer, the
 * gradient of log p[cell] with respect to a feature is W[cell] - sum p[j] W[j].
 * As in Grad-CAM, only positive evidence is kept, then the map is divided by
 * its maximum.
 */
export function mapForCell({ values, numCells, probs }: ActivationMaps, cell: number): Float32Array {
  const n = CAM_SIZE * CAM_SIZE;
  const out = new Float32Array(n);
  let hi = 0;
  for (let i = 0; i < n; i++) {
    const row = i * numCells;
    let expected = 0;
    for (let j = 0; j < numCells; j++) expected += probs[j] * values[row + j];
    const v = Math.max(0, values[row + cell] - expected);
    out[i] = v;
    if (v > hi) hi = v;
  }
  if (hi > 0) for (let i = 0; i < n; i++) out[i] /= hi;
  return out;
}
