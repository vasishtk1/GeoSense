import type { Metadata } from "next";
import Link from "next/link";
import Mark from "@/components/Mark";
import DistanceChart from "@/components/results/DistanceChart";
import ModelTable from "@/components/results/ModelTable";
import TrainingCurve from "@/components/results/TrainingCurve";
import { HEADLINE, NUM_CELLS, TEST_PHOTOS, formatKm, formatPct } from "@/lib/results";
import { DOCS_URL, REPO_URL } from "@/lib/site";
import styles from "./page.module.css";

export const metadata: Metadata = {
  title: "Results, GeoSense",
  description: "How accurate GeoSense is, measured on 50,000 photos it never saw during training.",
};

const STATS = [
  { label: "Median error", value: formatKm(HEADLINE.medianKm) },
  { label: "Right country", value: formatPct(HEADLINE.countryPct) },
  { label: "Within 750 km", value: formatPct(HEADLINE.within750Pct) },
  { label: "Model download", value: `${HEADLINE.sizeMb} MB` },
];

export default function ResultsPage() {
  return (
    <div className={styles.page}>
      <header className={styles.top}>
        <Link href="/" className={styles.wordmark}>
          <Mark />
          GeoSense
        </Link>
        <nav className={styles.nav}>
          <Link href="/">Try it</Link>
          <a href={REPO_URL} target="_blank" rel="noreferrer">
            Source
          </a>
        </nav>
      </header>

      <main>
        <h1 className={styles.title}>How well it works</h1>
        <p className={styles.lede}>
          Every number here comes from {TEST_PHOTOS.toLocaleString("en-US")} test photos the model
          never saw while training. Each guess is the center of one of {NUM_CELLS} regions, scored by
          its distance from where the photo was really taken.
        </p>

        <dl className={styles.stats}>
          {STATS.map((s) => (
            <div key={s.label} className={styles.stat}>
              <dt>{s.label}</dt>
              <dd>{s.value}</dd>
            </div>
          ))}
        </dl>

        <section className={styles.section} aria-labelledby="distance">
          <div className={styles.sectionHead}>
            <h2 id="distance">How far off the guesses land</h2>
          </div>
          <p className={styles.note}>
            The gap to each tick is the room left for a better model. Getting within 1 km is out of
            reach for this approach: a region&rsquo;s center is rarely that close to the photo.
          </p>
          <DistanceChart />
        </section>

        <section className={styles.section} aria-labelledby="compare">
          <div className={styles.sectionHead}>
            <h2 id="compare">Against a much bigger model</h2>
          </div>
          <p className={styles.note}>
            CLIP is about 75 times larger and roughly halves the median error. Training the small
            model to copy it (distillation) has not paid off yet: the first try came out about even.{" "}
            <a href={`${DOCS_URL}/distillation.md`} target="_blank" rel="noreferrer">
              What was tried
            </a>
          </p>
          <ModelTable />
        </section>

        <section className={styles.section} aria-labelledby="training">
          <div className={styles.sectionHead}>
            <h2 id="training">Training</h2>
          </div>
          <p className={styles.note}>
            How often the right region was the first guess, after each pass over the 190,000 training
            photos. The first two passes only trained the new last layer. Letting the rest of the
            network adjust gave the biggest jump, and the two lines stay close, so the model is not
            just memorizing its training photos.
          </p>
          <TrainingCurve />
        </section>

        <section className={styles.section} aria-labelledby="limits">
          <div className={styles.sectionHead}>
            <h2 id="limits">Limits</h2>
          </div>
          <ul className={styles.limits}>
            <li>
              It learned from street-level photos. Indoor shots, close-ups and selfies still get a
              guess, but it means little. A &ldquo;not confident&rdquo; note catches some of them.
            </li>
            <li>
              Answers are region centers, so even a perfect pick is often tens of kilometers off.
              Street-level precision would need a different approach.
            </li>
            <li>
              The test set keeps the real-world mix of countries, so places with many photos (the US,
              Europe, Japan) count for more than places with few.
            </li>
          </ul>
        </section>
      </main>

      <footer className={styles.footer}>
        Numbers from the December 2026 evaluation. Full details in{" "}
        <a href={`${DOCS_URL}/training.md`} target="_blank" rel="noreferrer">
          docs/training.md
        </a>
        .
      </footer>
    </div>
  );
}
