"use client";

import { useId, useState } from "react";
import FocusOverlay from "./FocusOverlay";
import styles from "./PhotoInput.module.css";

export type Photo = {
  src: string;
  name: string;
  width: number;
  height: number;
};

/** An activation map to draw over the photo, and which guess it explains. */
export type Focus = { map: Float32Array; label: string };

type Props = {
  photo: Photo | null;
  onFile: (file: File) => void;
  focus?: Focus | null;
  showFocus?: boolean;
  onToggleFocus?: () => void;
};

export default function PhotoInput({ photo, onFile, focus, showFocus, onToggleFocus }: Props) {
  const inputId = useId();
  const [dragging, setDragging] = useState(false);

  function handleFiles(files: FileList | null) {
    const file = files?.[0];
    if (file) onFile(file);
  }

  const input = (
    <input
      id={inputId}
      className={styles.input}
      type="file"
      accept="image/jpeg,image/png,image/webp"
      onChange={(e) => {
        handleFiles(e.target.files);
        e.target.value = "";
      }}
    />
  );

  return (
    <div
      className={styles.root}
      data-dragging={dragging || undefined}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        handleFiles(e.dataTransfer.files);
      }}
    >
      {photo ? (
        <figure className={styles.preview}>
          <div className={styles.frame}>
            {/* eslint-disable-next-line @next/next/no-img-element -- local blob URL */}
            <img src={photo.src} alt="The photo being located" className={styles.image} />
            {focus && showFocus && (
              <FocusOverlay map={focus.map} photoWidth={photo.width} photoHeight={photo.height} />
            )}
          </div>
          <figcaption className={styles.caption}>
            <span className={`mono ${styles.meta}`}>
              {photo.name} <span className={styles.dims}>{photo.width}x{photo.height}</span>
            </span>
            <span className={styles.actions}>
              {focus && (
                <button
                  type="button"
                  className={styles.replace}
                  aria-pressed={showFocus}
                  onClick={onToggleFocus}
                >
                  {showFocus ? "Hide focus" : "Show focus"}
                </button>
              )}
              <label htmlFor={inputId} className={styles.replace}>
                Replace
              </label>
            </span>
            {input}
          </figcaption>
          {focus && showFocus && (
            <p className={styles.focusNote}>
              Shaded: the parts of the photo that pushed the model toward{" "}
              <strong>{focus.label}</strong>.
              {photo.width !== photo.height && " The faded sides are cropped off before the model sees the photo."}
            </p>
          )}
        </figure>
      ) : (
        <label htmlFor={inputId} className={styles.drop}>
          <span className={styles.dropTitle}>Drop a photo here</span>
          <span className={styles.dropHint}>
            or <u>browse files</u>, or paste an image
          </span>
          {input}
        </label>
      )}
    </div>
  );
}
