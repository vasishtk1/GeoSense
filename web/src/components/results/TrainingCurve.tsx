"use client";

import { useEffect, useRef, useState } from "react";
import { EPOCHS, FINETUNE_FROM, formatPct } from "@/lib/results";
import styles from "./TrainingCurve.module.css";

const HEIGHT = 220;
const M = { top: 22, right: 96, bottom: 28, left: 36 };
const Y_MAX = 35;
const Y_TICKS = [0, 10, 20, 30];

/**
 * Train and validation accuracy per epoch. Drawn at the container's real
 * width (not scaled with a viewBox) so the text stays the same size as the page.
 */
export default function TrainingCurve() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [active, setActive] = useState<number | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const plotW = Math.max(0, width - M.left - M.right);
  const plotH = HEIGHT - M.top - M.bottom;
  const x = (epoch: number) => M.left + ((epoch - 1) / (EPOCHS.length - 1)) * plotW;
  const y = (pct: number) => M.top + plotH - (pct / Y_MAX) * plotH;
  const path = (key: "train" | "val") =>
    EPOCHS.map((e, i) => `${i ? "L" : "M"}${x(e.epoch).toFixed(1)},${y(e[key]).toFixed(1)}`).join("");

  function onPointer(e: React.PointerEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - box.left - M.left;
    const i = Math.round((px / plotW) * (EPOCHS.length - 1));
    setActive(Math.min(EPOCHS.length - 1, Math.max(0, i)));
  }

  function onKey(e: React.KeyboardEvent) {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const step = e.key === "ArrowRight" ? 1 : -1;
    setActive((a) => Math.min(EPOCHS.length - 1, Math.max(0, (a ?? (step > 0 ? -1 : EPOCHS.length)) + step)));
  }

  const last = EPOCHS[EPOCHS.length - 1];
  const point = active === null ? null : EPOCHS[active];
  const fineX = x(FINETUNE_FROM - 0.5);

  return (
    <figure className={styles.figure}>
      <div
        ref={ref}
        className={styles.plot}
        style={{ height: HEIGHT }}
        tabIndex={0}
        role="img"
        aria-label={`Right region as the first guess, by epoch. Validation rose from ${formatPct(EPOCHS[0].val)} to ${formatPct(last.val)}, train from ${formatPct(EPOCHS[0].train)} to ${formatPct(last.train)}. Use the arrow keys to step through epochs.`}
        onKeyDown={onKey}
        onBlur={() => setActive(null)}
      >
        {width > 0 && (
          <svg width={width} height={HEIGHT} onPointerMove={onPointer} onPointerLeave={() => setActive(null)}>
            {Y_TICKS.map((t) => (
              <g key={t}>
                <line className={styles.grid} x1={M.left} x2={M.left + plotW} y1={y(t)} y2={y(t)} />
                <text className={styles.tickY} x={M.left - 8} y={y(t)} dy="0.32em">
                  {t}%
                </text>
              </g>
            ))}
            {EPOCHS.map((e) => (
              <text key={e.epoch} className={styles.tickX} x={x(e.epoch)} y={HEIGHT - 8}>
                {e.epoch}
              </text>
            ))}

            <line className={styles.reference} x1={fineX} x2={fineX} y1={M.top - 6} y2={M.top + plotH} />
            <text className={styles.referenceLabel} x={fineX + 6} y={M.top - 8}>
              Fine-tuning starts
            </text>

            <path className={styles.train} d={path("train")} />
            <path className={styles.val} d={path("val")} />

            <circle className={styles.dotTrain} cx={x(last.epoch)} cy={y(last.train)} r={4} />
            <circle className={styles.dotVal} cx={x(last.epoch)} cy={y(last.val)} r={4} />
            <text className={styles.end} x={x(last.epoch) + 10} y={y(last.train)} dy="0.32em">
              Train {formatPct(last.train)}
            </text>
            <text className={styles.endStrong} x={x(last.epoch) + 10} y={y(last.val)} dy="0.32em">
              Validation {formatPct(last.val)}
            </text>

            {point && (
              <g>
                <line className={styles.crosshair} x1={x(point.epoch)} x2={x(point.epoch)} y1={M.top} y2={M.top + plotH} />
                <circle className={styles.dotTrain} cx={x(point.epoch)} cy={y(point.train)} r={4} />
                <circle className={styles.dotVal} cx={x(point.epoch)} cy={y(point.val)} r={4} />
              </g>
            )}
            <rect x={M.left - 12} y={M.top} width={plotW + 24} height={plotH} fill="transparent" />
          </svg>
        )}

        {point && (
          <div
            className={styles.tip}
            style={{
              left: x(point.epoch),
              top: M.top,
              transform: `translateX(${point.epoch > EPOCHS.length / 2 ? "calc(-100% - 10px)" : "10px"})`,
            }}
          >
            <span className={styles.tipHead}>Epoch {point.epoch}</span>
            <span>
              <i className={styles.keyVal} />
              <strong>{formatPct(point.val)}</strong> validation
            </span>
            <span>
              <i className={styles.keyTrain} />
              <strong>{formatPct(point.train)}</strong> train
            </span>
          </div>
        )}
      </div>
      <div className={styles.axisName}>Epoch</div>

      <details className={styles.table}>
        <summary>Show as a table</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">Epoch</th>
              <th scope="col">Train</th>
              <th scope="col">Validation</th>
            </tr>
          </thead>
          <tbody>
            {EPOCHS.map((e) => (
              <tr key={e.epoch}>
                <th scope="row">{e.epoch}</th>
                <td>{formatPct(e.train)}</td>
                <td>{formatPct(e.val)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
