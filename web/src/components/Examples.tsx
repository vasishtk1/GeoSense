import type { Example } from "@/lib/examples";
import styles from "./Examples.module.css";

type Props = {
  examples: Example[];
  selected: string | null;
  onPick: (example: Example) => void;
};

export default function Examples({ examples, selected, onPick }: Props) {
  return (
    <div className={styles.root}>
      <p className={styles.label}>Or try one of these</p>
      <ul className={styles.grid}>
        {examples.map((example, i) => (
          <li key={example.slug}>
            <button
              type="button"
              className={styles.item}
              aria-pressed={selected === example.slug}
              aria-label={`Example photo ${i + 1}`}
              onClick={() => onPick(example)}
            >
              {/* eslint-disable-next-line @next/next/no-img-element -- tiny static thumbnails */}
              <img src={example.src} alt="" className={styles.thumb} loading="lazy" />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
