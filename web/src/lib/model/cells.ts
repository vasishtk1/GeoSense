import type { Cell } from "./types";

/** The shape of cells.json, written by training/export.py. */
type CellsFile = { cells: { lat: number; lon: number; country: string }[] };

/** Countries split into at least this many cells get a direction, like "Northern Italy". */
const MIN_CELLS_FOR_DIRECTION = 6;

const NS = ["South", "", "North"];
const EW = ["west", "", "east"];

function countryName(code: string, names: Intl.DisplayNames): string {
  try {
    return names.of(code) ?? code;
  } catch {
    return code;
  }
}

/** Which third (0, 1 or 2) a value falls in among a country's own cells. */
function third(value: number, sorted: number[]): number {
  const below = sorted.filter((v) => v < value).length / sorted.length;
  return below < 1 / 3 ? 0 : below < 2 / 3 ? 1 : 2;
}

/**
 * "Northern", "Southeastern", "Central"...: where a cell sits relative to the
 * other cells of its country. Thirds are taken by rank, not by distance, so a
 * far-off piece of a country (like Alaska) does not stretch the scale.
 */
function direction(cell: { lat: number; lon: number }, lats: number[], lons: number[]): string {
  const ns = NS[third(cell.lat, lats)];
  const ew = EW[third(cell.lon, lons)];
  if (!ns && !ew) return "Central";
  if (!ns) return ew === "west" ? "Western" : "Eastern";
  if (!ew) return `${ns}ern`;
  return `${ns}${ew}ern`;
}

/** Turn cells.json into named cells, in the same order as the model's outputs. */
export function parseCells(file: unknown): Cell[] {
  const raw = (file as CellsFile).cells;
  const names = new Intl.DisplayNames(["en"], { type: "region" });

  const byCountry = new Map<string, { lats: number[]; lons: number[] }>();
  for (const c of raw) {
    const entry = byCountry.get(c.country) ?? { lats: [], lons: [] };
    entry.lats.push(c.lat);
    entry.lons.push(c.lon);
    byCountry.set(c.country, entry);
  }
  for (const entry of byCountry.values()) {
    entry.lats.sort((a, b) => a - b);
    entry.lons.sort((a, b) => a - b);
  }

  return raw.map((c, id) => {
    const name = countryName(c.country, names);
    const group = byCountry.get(c.country)!;
    const place =
      group.lats.length >= MIN_CELLS_FOR_DIRECTION ? `${direction(c, group.lats, group.lons)} ${name}` : name;
    return { id, lat: c.lat, lon: c.lon, place };
  });
}
