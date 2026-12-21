/**
 * Downloads the trained model from its public Hugging Face repo.
 *
 * The URL pins an exact commit, so uploading a new model to the repo never
 * changes what a deployed site loads. Because a pinned file can never change,
 * it is kept in the browser's Cache Storage and later visits skip the
 * download entirely.
 */

const REPO = "vasishtk1/geosense-mobilenetv3";
const REVISION = "fc03dd74b048044a5cdf1eeeaaf4c6bdb1bffa8c";
const CACHE_NAME = `geosense-model-${REVISION.slice(0, 12)}`;

export const MODEL_REPO_URL = `https://huggingface.co/${REPO}`;

export function fileUrl(name: string): string {
  return `https://huggingface.co/${REPO}/resolve/${REVISION}/${name}`;
}

/** Bytes received so far and the expected total, for a progress bar. */
export type Progress = { loaded: number; total: number };

export type ModelFiles = {
  modelJson: unknown;
  cellsJson: unknown;
  weights: ArrayBuffer;
};

async function openCache(): Promise<Cache | null> {
  try {
    return typeof caches === "undefined" ? null : await caches.open(CACHE_NAME);
  } catch {
    return null; // private browsing modes can refuse storage
  }
}

async function fetchOnce(url: string, cache: Cache | null): Promise<Response> {
  const cached = await cache?.match(url);
  if (cached) return cached;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not download ${url} (${response.status})`);
  // not awaited: put() only resolves once the whole body has arrived, which
  // would hide the download progress
  cache?.put(url, response.clone()).catch(() => {});
  return response;
}

/** Read a response body, reporting each chunk as it arrives. */
async function readWithProgress(response: Response, onChunk: (bytes: number) => void): Promise<Uint8Array> {
  if (!response.body) {
    const buffer = new Uint8Array(await response.arrayBuffer());
    onChunk(buffer.byteLength);
    return buffer;
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.byteLength;
    onChunk(value.byteLength);
  }
  const out = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

type Manifest = { weightsManifest: { paths: string[] }[] };

/** Fetch model.json, cells.json and every weight shard, reporting progress in bytes. */
export async function downloadModel(onProgress: (p: Progress) => void): Promise<ModelFiles> {
  const cache = await openCache();
  const [modelJson, cellsJson] = await Promise.all(
    ["model.json", "cells.json"].map(async (name) => (await fetchOnce(fileUrl(name), cache)).json()),
  );

  const paths = (modelJson as Manifest).weightsManifest.flatMap((group) => group.paths);
  const responses = await Promise.all(paths.map((p) => fetchOnce(fileUrl(p), cache)));
  const total = responses.reduce((sum, r) => sum + Number(r.headers.get("content-length") ?? 0), 0);

  let loaded = 0;
  onProgress({ loaded, total });
  const shards = await Promise.all(
    responses.map((r) =>
      readWithProgress(r, (bytes) => {
        loaded += bytes;
        onProgress({ loaded, total: Math.max(total, loaded) });
      }),
    ),
  );

  // The weights are one buffer split across shard files; join them back up.
  const weights = new Uint8Array(shards.reduce((sum, s) => sum + s.byteLength, 0));
  let offset = 0;
  for (const shard of shards) {
    weights.set(shard, offset);
    offset += shard.byteLength;
  }
  return { modelJson, cellsJson, weights: weights.buffer };
}
