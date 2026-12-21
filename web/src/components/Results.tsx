import type { Example } from "@/lib/examples";
import { formatCoord, formatKm, haversineKm } from "@/lib/geo";
import type { Prediction } from "@/lib/model";
import { AREA_RADIUS_KM, LOW_CONFIDENCE } from "@/lib/model/confidence";
import styles from "./Results.module.css";

type Props = {
  prediction: Prediction;
  actual: Example | null;
  active: number | null;
  onActivate: (index: number | null) => void;
  modelName: string;
};

function percent(p: number) {
  if (p < 0.01) return "<1%";
  return `${Math.round(p * 100)}%`;
}

export default function Results({ prediction, actual, active, onActivate, modelName }: Props) {
  const top = prediction.guesses[0];
  const errorKm = actual && top ? haversineKm(top.cell, actual) : null;

  return (
    <section className={styles.root} aria-labelledby="results-heading">
      <div className={styles.head}>
        <h2 id="results-heading" className={styles.heading}>
          Top guesses
        </h2>
        <span className={`mono ${styles.timing}`}>
          {modelName}, {prediction.elapsedMs < 1 ? "<1" : Math.round(prediction.elapsedMs)} ms on
          device
        </span>
      </div>

      {prediction.areaConfidence < LOW_CONFIDENCE && (
        <p className={styles.unsure}>
          <strong>Not confident.</strong> Only {Math.round(prediction.areaConfidence * 100)}% of its
          confidence is within {AREA_RADIUS_KM} km of the top guess. GeoSense works best on outdoor,
          street-level photos.
        </p>
      )}

      <ol className={styles.list}>
        {prediction.guesses.map((guess, i) => (
          <li
            key={guess.cell.id}
            className={styles.row}
            data-rank={i}
            data-active={active === i || undefined}
            onMouseEnter={() => onActivate(i)}
            onMouseLeave={() => onActivate(null)}
          >
            <span className={`mono ${styles.rank}`}>{i + 1}</span>
            <span className={styles.place}>
              {guess.cell.place}
              <span className={`mono ${styles.coord}`}>{formatCoord(guess.cell)}</span>
            </span>
            <span className={`mono ${styles.prob}`}>{percent(guess.probability)}</span>
            <span className={styles.bar} aria-hidden="true">
              <span style={{ width: `${Math.max(1, guess.probability * 100)}%` }} />
            </span>
          </li>
        ))}
      </ol>

      {actual && errorKm !== null && (
        <div className={styles.actual}>
          <span className={styles.actualMark} aria-hidden="true" />
          <div>
            <p className={styles.actualLabel}>Actually taken in</p>
            <p className={styles.actualPlace}>{actual.place}</p>
            <p className={`mono ${styles.coord}`}>{formatCoord(actual)}</p>
            <p className={styles.error}>
              Top guess was <strong className="mono">{formatKm(errorKm)}</strong> away.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
