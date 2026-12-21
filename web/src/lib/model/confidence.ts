import { haversineKm } from "../geo";
import type { Guess } from "./types";

/** How far from the top guess still counts as "the same area". */
export const AREA_RADIUS_KM = 750;

/** Below this share of confidence near the top guess, the UI warns the user. */
export const LOW_CONFIDENCE = 0.2;

/**
 * Share of the model's confidence that sits within AREA_RADIUS_KM of its top guess.
 *
 * The top cell's own probability is a poor measure on its own. Cells are
 * small and the model was trained to spread credit over neighbors, so a
 * sure guess often looks like 8% each on five cells next to each other.
 * Summing over the surrounding area asks the real question: how sure is it
 * about this part of the world? A selfie or an indoor photo spreads its
 * probability over several continents and scores low.
 */
export function areaConfidence(distribution: Guess[]): number {
  const top = distribution[0];
  if (!top) return 0;
  return distribution.reduce(
    (sum, g) => (haversineKm(top.cell, g.cell) <= AREA_RADIUS_KM ? sum + g.probability : sum),
    0,
  );
}
