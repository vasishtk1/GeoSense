"use client";

import { useEffect, useRef } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import styles from "./MapView.module.css";

const STYLE_URL = "https://tiles.openfreemap.org/styles/positron";

/** Quiet the basemap so predictions are the loudest thing on screen. */
function tuneBasemap(map: MapLibreMap) {
  map.setPaintProperty("background", "background-color", "#f1f0eb");
  map.setPaintProperty("water", "fill-color", "#dde2e4");
}

export default function MapView() {
  const container = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    let map: MapLibreMap | undefined;

    (async () => {
      const maplibre = await import("maplibre-gl");
      if (cancelled || !container.current) return;
      maplibre.setWorkerUrl(new URL("/vendor/maplibre-gl-worker.mjs", window.location.href).href);
      map = new maplibre.Map({
        container: container.current,
        style: STYLE_URL,
        center: [15, 25],
        zoom: 1.9,
        attributionControl: { compact: true },
      });
      map.addControl(new maplibre.NavigationControl({ showCompass: false }), "top-right");
      map.on("style.load", () => {
        map?.setProjection({ type: "globe" });
        if (map) tuneBasemap(map);
      });
    })();

    return () => {
      cancelled = true;
      map?.remove();
    };
  }, []);

  return <div ref={container} className={styles.map} aria-label="Map" role="region" />;
}
