"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { EXAMPLES, type Example } from "@/lib/examples";
import { getModel, subscribeToLoad, type LoadState, type Prediction } from "@/lib/model";
import { mapForCell } from "@/lib/model/cam";
import Examples from "./Examples";
import MapView from "./MapView";
import Mark from "./Mark";
import ModelStatus from "./ModelStatus";
import PhotoInput, { type Focus, type Photo } from "./PhotoInput";
import Results from "./Results";
import { REPO_URL } from "@/lib/site";
import styles from "./GeoSense.module.css";

const MAX_BYTES = 25 * 1024 * 1024;
const ACCEPTED = ["image/jpeg", "image/png", "image/webp"];

type Status = "idle" | "running" | "done" | "error";

export default function GeoSense() {
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [example, setExample] = useState<Example | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [active, setActive] = useState<number | null>(null);
  const [modelName, setModelName] = useState("");
  const [load, setLoad] = useState<LoadState>({ phase: "idle" });
  const [showFocus, setShowFocus] = useState(true);
  const runId = useRef(0);
  const photoUrl = useRef<string | null>(null);

  const locate = useCallback(async (blob: Blob, name: string, from: Example | null) => {
    const id = ++runId.current;
    const isCurrent = () => id === runId.current;
    setStatus("running");
    setError(null);
    setPrediction(null);
    setActive(null);
    setExample(from);

    let bitmap: ImageBitmap;
    try {
      bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
    } catch {
      if (isCurrent()) {
        setStatus("error");
        setError("That file could not be read as an image.");
      }
      return;
    }

    if (photoUrl.current) URL.revokeObjectURL(photoUrl.current);
    photoUrl.current = URL.createObjectURL(blob);
    setPhoto({ src: photoUrl.current, name, width: bitmap.width, height: bitmap.height });

    try {
      const model = await getModel();
      const result = await model.predict(bitmap);
      if (isCurrent()) {
        setModelName(model.name);
        setPrediction(result);
        setStatus("done");
      }
    } catch {
      if (isCurrent()) {
        setStatus("error");
        setError("Something went wrong while running the model on this photo.");
      }
    } finally {
      bitmap.close();
    }
  }, []);

  const handleFile = useCallback(
    (file: File) => {
      if (!ACCEPTED.includes(file.type)) {
        setStatus("error");
        setError("Use a JPEG, PNG or WebP image.");
        return;
      }
      if (file.size > MAX_BYTES) {
        setStatus("error");
        setError("That image is over 25 MB. Try a smaller one.");
        return;
      }
      locate(file, file.name, null);
    },
    [locate],
  );

  const handleExample = useCallback(
    async (ex: Example) => {
      const response = await fetch(ex.src);
      locate(await response.blob(), `example-${EXAMPLES.indexOf(ex) + 1}.jpg`, ex);
    },
    [locate],
  );

  // The activation map for the hovered guess, or the top guess.
  const focus = useMemo<Focus | null>(() => {
    if (!prediction?.activation) return null;
    const index = active ?? 0;
    const guess = prediction.guesses[index];
    if (!guess) return null;
    return { map: mapForCell(prediction.activation, guess.cell.id) };
  }, [prediction, active]);

  // Start downloading the model as soon as the page opens, so it is usually
  // ready by the time someone picks a photo.
  useEffect(() => {
    const stop = subscribeToLoad(setLoad);
    getModel().catch(() => {});
    return stop;
  }, []);

  const retryLoad = useCallback(() => {
    getModel().catch(() => {});
  }, []);

  // Paste an image from the clipboard anywhere on the page.
  useEffect(() => {
    function onPaste(e: ClipboardEvent) {
      const file = Array.from(e.clipboardData?.files ?? []).find((f) => f.type.startsWith("image/"));
      if (file) {
        e.preventDefault();
        handleFile(file);
      }
    }
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleFile]);

  return (
    <main className={styles.app}>
      <aside className={styles.panel}>
        <header className={styles.header}>
          <div className={styles.brand}>
            <span className={styles.wordmark}>
              <Mark />
              GeoSense
            </span>
            <nav className={styles.links}>
              <Link href="/results">Results</Link>
              <a href={REPO_URL} target="_blank" rel="noreferrer">
                Source
              </a>
            </nav>
          </div>
          <h1 className={styles.title}>Where was this photo taken?</h1>
          <p className={styles.lede}>
            Upload a street-level photo. The model runs on this device, so the photo is never
            uploaded.
          </p>
        </header>

        <div className={styles.body}>
          <ModelStatus state={load} onRetry={retryLoad} />

          <PhotoInput
            photo={photo}
            onFile={handleFile}
            focus={focus}
            showFocus={showFocus}
            onToggleFocus={() => setShowFocus((v) => !v)}
          />
          <Examples examples={EXAMPLES} selected={example?.slug ?? null} onPick={handleExample} />

          <div className={styles.status} aria-live="polite">
            {status === "running" && (load.phase === "ready" ? "Locating..." : "Waiting for the model to load...")}
            {status === "error" && <span className={styles.error}>{error}</span>}
          </div>

          {prediction && (
            <Results
              prediction={prediction}
              actual={example}
              active={active}
              onActivate={setActive}
              modelName={modelName}
            />
          )}
        </div>

        <footer className={styles.footer}>
          Example photos from OpenStreetView-5M, CC BY-SA 4.0.
        </footer>
      </aside>
      <div className={styles.mapArea}>
        <MapView prediction={prediction} actual={example} active={active} onActivate={setActive} />
      </div>
    </main>
  );
}
