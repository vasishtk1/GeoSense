import type { LatLon } from "./geo";

export type Example = LatLon & {
  slug: string;
  src: string;
  /** Where the photo was actually taken, revealed after the guess. */
  place: string;
};

// Street-level photos from the OpenStreetView-5M test set (CC BY-SA 4.0).
// They are never used for training.
export const EXAMPLES: Example[] = [
  { slug: "japan", src: "/examples/japan.jpg", lat: 35.45627, lon: 134.98042, place: "Toyooka, Hyogo, Japan" },
  { slug: "norway", src: "/examples/norway.jpg", lat: 61.29988, lon: 10.25097, place: "Tretten, Oppland, Norway" },
  { slug: "thailand", src: "/examples/thailand.jpg", lat: 9.98376, lon: 98.62622, place: "Ranong, Thailand" },
  { slug: "brazil", src: "/examples/brazil.jpg", lat: -12.61813, lon: -40.27206, place: "Itaberaba, Bahia, Brazil" },
];
