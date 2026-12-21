import type { LoadState } from "@/lib/model";
import styles from "./ModelStatus.module.css";

const mb = (bytes: number) => (bytes / 1e6).toFixed(1);

type Props = { state: LoadState; onRetry: () => void };

/** One quiet line about the model: downloading, starting, ready or failed. */
export default function ModelStatus({ state, onRetry }: Props) {
  if (state.phase === "idle") return null;

  if (state.phase === "error") {
    return (
      <div className={styles.root} role="alert">
        <span className={styles.error}>The model could not be downloaded.</span>
        <button type="button" className={styles.retry} onClick={onRetry}>
          Try again
        </button>
      </div>
    );
  }

  const fraction =
    state.phase === "downloading" ? (state.total ? state.loaded / state.total : 0) : 1;

  return (
    <div className={styles.root} aria-live="polite">
      <div className={styles.line}>
        <span className={styles.label}>
          {state.phase === "downloading" && "Downloading model"}
          {state.phase === "starting" && "Starting model"}
          {state.phase === "ready" && "Model ready"}
        </span>
        <span className={`mono ${styles.detail}`}>
          {state.phase === "downloading" &&
            (state.total ? `${mb(state.loaded)} / ${mb(state.total)} MB` : "")}
          {state.phase === "ready" &&
            `${state.total ? `${mb(state.total)} MB, ` : ""}runs on your ${state.backend === "webgl" ? "GPU" : "CPU"}`}
        </span>
      </div>
      {state.phase !== "ready" && (
        <span className={styles.track} aria-hidden="true">
          <span className={styles.fill} style={{ transform: `scaleX(${fraction})` }} />
        </span>
      )}
    </div>
  );
}
