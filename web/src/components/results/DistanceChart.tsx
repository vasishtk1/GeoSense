import { DISTANCE, NUM_CELLS, formatKm, formatPct } from "@/lib/results";
import styles from "./DistanceChart.module.css";

const TICKS = [0, 25, 50, 75, 100];

/**
 * One row per distance: a bar for the share of guesses that landed within it,
 * and a tick for the best possible share with these regions (the ceiling).
 * Plain HTML so the text stays sharp at every width.
 */
export default function DistanceChart() {
  return (
    <figure className={styles.figure}>
      <div className={styles.legend} aria-hidden="true">
        <span>
          <i className={styles.keyBar} />
          Guesses within this distance
        </span>
        <span>
          <i className={styles.keyTick} />
          Best possible with {NUM_CELLS} regions
        </span>
      </div>

      <div className={styles.chart}>
        {DISTANCE.map((d) => (
          <div
            key={d.km}
            className={styles.row}
            tabIndex={0}
            aria-label={`Within ${formatKm(d.km)}: ${formatPct(d.model)} of guesses. Best possible: ${formatPct(d.ceiling)}.`}
          >
            <span className={styles.label}>{formatKm(d.km)}</span>
            <span className={styles.track}>
              {d.model > 0 && <span className={styles.bar} style={{ width: `${d.model}%` }} />}
              <span className={styles.tick} style={{ left: `${d.ceiling}%` }} />
              <span className={styles.tip} role="presentation">
                <strong>{formatPct(d.model)}</strong> of guesses
                <span className={styles.tipSub}>, best possible {formatPct(d.ceiling)}</span>
              </span>
            </span>
            <span className={styles.value}>{formatPct(d.model)}</span>
          </div>
        ))}

        <div className={styles.axis} aria-hidden="true">
          <span />
          <span className={styles.axisTrack}>
            {TICKS.map((t) => (
              <span key={t} style={{ left: `${t}%` }} data-edge={t === 0 ? "start" : t === 100 ? "end" : undefined}>
                {t}%
              </span>
            ))}
          </span>
          <span />
        </div>
      </div>

      <details className={styles.table}>
        <summary>Show as a table</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">Within</th>
              <th scope="col">Guesses</th>
              <th scope="col">Best possible</th>
            </tr>
          </thead>
          <tbody>
            {DISTANCE.map((d) => (
              <tr key={d.km}>
                <th scope="row">{formatKm(d.km)}</th>
                <td>{formatPct(d.model)}</td>
                <td>{formatPct(d.ceiling)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
