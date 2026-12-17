export type LatLon = { lat: number; lon: number };

const EARTH_RADIUS_KM = 6371;
const toRad = (deg: number) => (deg * Math.PI) / 180;

/** Great-circle distance in kilometers. */
export function haversineKm(a: LatLon, b: LatLon): number {
  const dLat = toRad(b.lat - a.lat);
  const dLon = toRad(b.lon - a.lon);
  const h =
    Math.sin(dLat / 2) ** 2 + Math.cos(toRad(a.lat)) * Math.cos(toRad(b.lat)) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

/** "35.46° N, 134.98° E" */
export function formatCoord({ lat, lon }: LatLon): string {
  const ns = lat >= 0 ? "N" : "S";
  const ew = lon >= 0 ? "E" : "W";
  return `${Math.abs(lat).toFixed(2)}° ${ns}, ${Math.abs(lon).toFixed(2)}° ${ew}`;
}

/** "under 1 km", "87 km", "1,240 km" */
export function formatKm(km: number): string {
  if (km < 1) return "under 1 km";
  return `${Math.round(km).toLocaleString("en-US")} km`;
}

/**
 * Points along the shortest path between two places, for drawing on a map.
 * Longitudes are unwrapped so lines crossing the date line stay continuous.
 */
export function greatCircle(a: LatLon, b: LatLon, steps = 64): [number, number][] {
  const toVec = ({ lat, lon }: LatLon) => {
    const [la, lo] = [toRad(lat), toRad(lon)];
    return [Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)];
  };
  const [p, q] = [toVec(a), toVec(b)];
  const omega = Math.acos(Math.min(1, Math.max(-1, p[0] * q[0] + p[1] * q[1] + p[2] * q[2])));
  if (omega < 1e-9) return [[a.lon, a.lat], [b.lon, b.lat]];

  const points: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const s1 = Math.sin((1 - t) * omega) / Math.sin(omega);
    const s2 = Math.sin(t * omega) / Math.sin(omega);
    const [x, y, z] = [0, 1, 2].map((k) => s1 * p[k] + s2 * q[k]);
    let lon = (Math.atan2(y, x) * 180) / Math.PI;
    const lat = (Math.atan2(z, Math.hypot(x, y)) * 180) / Math.PI;
    const prev = points[points.length - 1];
    if (prev) lon += 360 * Math.round((prev[0] - lon) / 360);
    points.push([lon, lat]);
  }
  return points;
}
