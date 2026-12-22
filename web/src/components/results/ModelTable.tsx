import { MODELS, formatKm, formatPct } from "@/lib/results";
import styles from "./ModelTable.module.css";

export default function ModelTable() {
  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <thead>
          <tr className={styles.group}>
            <td colSpan={3} />
            <th scope="colgroup" colSpan={3}>
              Guesses within
            </th>
            <td />
          </tr>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">Size</th>
            <th scope="col">Median error</th>
            <th scope="col">200 km</th>
            <th scope="col">750 km</th>
            <th scope="col">2,500 km</th>
            <th scope="col">Right country</th>
          </tr>
        </thead>
        <tbody>
          {MODELS.map((m) => (
            <tr key={m.name} data-live={m.live || undefined}>
              <th scope="row">
                <span className={styles.name}>{m.name}</span>
                <span className={styles.sub}>{m.note}</span>
              </th>
              <td>{m.size}</td>
              <td>{formatKm(m.medianKm)}</td>
              <td>{formatPct(m.within200)}</td>
              <td>{formatPct(m.within750)}</td>
              <td>{formatPct(m.within2500)}</td>
              <td>{formatPct(m.country)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
