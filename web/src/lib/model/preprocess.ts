/**
 * Turns a photo into the exact input the model was trained on.
 *
 * Training photos went through these steps (data/images.py, then
 * training/dataset.py center_crop):
 *   1. shrink so the shorter side is 256 pixels
 *   2. take the largest centered square (256 by 256)
 *   3. shrink that square to 224 by 224
 *   4. RGB values from 0 to 255; the model scales them itself
 *
 * Doing anything else here, like squashing the whole photo into a square or
 * scaling values to 0 to 1, would not crash. The model would just quietly get
 * worse, because it would be seeing photos unlike the ones it learned from.
 */

export const INPUT_SIZE = 224;
const TRAINING_SIZE = 256;

/** The centered square of the photo, in source pixels. */
export function centerSquare(width: number, height: number) {
  const side = Math.min(width, height);
  return { x: Math.floor((width - side) / 2), y: Math.floor((height - side) / 2), side };
}

function canvas(size: number) {
  const c = new OffscreenCanvas(size, size);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("This browser cannot draw images off screen.");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  return { c, ctx };
}

/**
 * Returns 224 * 224 * 3 values, row by row, RGB, 0 to 255.
 *
 * Cropping before shrinking gives the same pixels as shrinking then cropping,
 * and only touches the part of the photo that is kept. The two shrinking
 * steps mirror training: one large step to 256, then a small one to 224.
 */
export function prepare(image: CanvasImageSource & { width: number; height: number }): Float32Array {
  const { x, y, side } = centerSquare(image.width, image.height);

  const mid = canvas(TRAINING_SIZE);
  mid.ctx.drawImage(image, x, y, side, side, 0, 0, TRAINING_SIZE, TRAINING_SIZE);

  const out = canvas(INPUT_SIZE);
  out.ctx.drawImage(mid.c, 0, 0, INPUT_SIZE, INPUT_SIZE);

  const rgba = out.ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const rgb = new Float32Array(INPUT_SIZE * INPUT_SIZE * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return rgb;
}
