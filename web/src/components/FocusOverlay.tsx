"use client";

import { useEffect, useRef } from "react";
import { CAM_SIZE } from "@/lib/model/cam";
import { centerSquare } from "@/lib/model/preprocess";
import styles from "./FocusOverlay.module.css";

// Same warm ramp as the map heatmap, so "hot" means the same thing in both places.
const RAMP: [number, [number, number, number, number]][] = [
  [0, [217, 72, 31, 0]],
  [0.35, [240, 160, 110, 0.1]],
  [0.6, [226, 100, 55, 0.4]],
  [0.85, [217, 72, 31, 0.62]],
  [1, [150, 40, 10, 0.75]],
];

function color(v: number): [number, number, number, number] {
  for (let i = 1; i < RAMP.length; i++) {
    const [b, cb] = RAMP[i];
    if (v <= b) {
      const [a, ca] = RAMP[i - 1];
      const t = (v - a) / (b - a);
      return ca.map((c, k) => c + (cb[k] - c) * t) as [number, number, number, number];
    }
  }
  return RAMP[RAMP.length - 1][1];
}

type Props = {
  /** 7 x 7 values from 0 to 1, row by row. */
  map: Float32Array;
  /** The photo's own size; the overlay matches the img's object-fit: cover. */
  photoWidth: number;
  photoHeight: number;
};

/**
 * Draws an activation map over the photo preview.
 *
 * The model only sees the centered square of the photo, so the map covers
 * that square and the cropped-off sides are dimmed. The 7 x 7 grid is
 * stretched with smoothing, which is honest about how coarse it is while
 * avoiding hard blocks.
 */
export default function FocusOverlay({ map, photoWidth, photoHeight }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;

    function draw() {
      if (!canvas) return;
      const { width: w, height: h } = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext("2d");
      if (!ctx || !w || !h) return;
      ctx.scale(dpr, dpr);

      // where the img (object-fit: cover) puts the photo inside the box
      const scale = Math.max(w / photoWidth, h / photoHeight);
      const ox = (w - photoWidth * scale) / 2;
      const oy = (h - photoHeight * scale) / 2;
      const sq = centerSquare(photoWidth, photoHeight);
      const x = ox + sq.x * scale;
      const y = oy + sq.y * scale;
      const side = sq.side * scale;

      // dim what the model never saw
      ctx.fillStyle = "rgba(247, 246, 242, 0.55)";
      ctx.fillRect(0, 0, w, h);
      ctx.clearRect(x, y, side, side);

      const cells = new ImageData(CAM_SIZE, CAM_SIZE);
      map.forEach((v, i) => {
        const [r, g, b, a] = color(v);
        cells.data.set([r, g, b, Math.round(a * 255)], i * 4);
      });
      const grid = new OffscreenCanvas(CAM_SIZE, CAM_SIZE);
      grid.getContext("2d")?.putImageData(cells, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(grid, x, y, side, side);

      ctx.strokeStyle = "rgba(22, 24, 26, 0.35)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, side - 1, side - 1);
    }

    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [map, photoWidth, photoHeight]);

  return <canvas ref={ref} className={styles.overlay} aria-hidden="true" />;
}
