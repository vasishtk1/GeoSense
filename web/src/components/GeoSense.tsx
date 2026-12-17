"use client";

import Mark from "./Mark";
import MapView from "./MapView";
import styles from "./GeoSense.module.css";

const REPO_URL = "https://github.com/vasishtk1/GeoSense";

export default function GeoSense() {
  return (
    <main className={styles.app}>
      <aside className={styles.panel}>
        <header className={styles.header}>
          <div className={styles.brand}>
            <span className={styles.wordmark}>
              <Mark />
              GeoSense
            </span>
            <a className={styles.source} href={REPO_URL} target="_blank" rel="noreferrer">
              Source
            </a>
          </div>
          <h1 className={styles.title}>Where was this photo taken?</h1>
          <p className={styles.lede}>
            Upload a street-level photo. The model runs on this device, so the photo is never
            uploaded.
          </p>
        </header>
        <div className={styles.body} />
      </aside>
      <div className={styles.mapArea}>
        <MapView />
      </div>
    </main>
  );
}
