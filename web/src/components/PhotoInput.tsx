"use client";

import { useId, useState } from "react";
import styles from "./PhotoInput.module.css";

export type Photo = {
  src: string;
  name: string;
  width: number;
  height: number;
};

type Props = {
  photo: Photo | null;
  onFile: (file: File) => void;
};

export default function PhotoInput({ photo, onFile }: Props) {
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
          {/* eslint-disable-next-line @next/next/no-img-element -- local blob URL */}
          <img src={photo.src} alt="The photo being located" className={styles.image} />
          <figcaption className={styles.caption}>
            <span className={`mono ${styles.meta}`}>
              {photo.name} <span className={styles.dims}>{photo.width}x{photo.height}</span>
            </span>
            <label htmlFor={inputId} className={styles.replace}>
              Replace
            </label>
            {input}
          </figcaption>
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
