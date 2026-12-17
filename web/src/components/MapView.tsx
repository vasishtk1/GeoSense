"use client";

import { useEffect, useRef, useState } from "react";
import type { GeoJSONSource, Map as MapLibreMap, Marker } from "maplibre-gl";
import { greatCircle } from "@/lib/geo";
import type { Example } from "@/lib/examples";
import type { Prediction } from "@/lib/model";
import styles from "./MapView.module.css";

type MapLibre = typeof import("maplibre-gl");

type Props = {
  prediction: Prediction | null;
  actual: Example | null;
  active: number | null;
  onActivate: (index: number | null) => void;
};

const STYLE_URL = "https://tiles.openfreemap.org/styles/positron";
const EMPTY: GeoJSON.FeatureCollection = { type: "FeatureCollection", features: [] };

/** Quiet the basemap so predictions are the loudest thing on screen. */
function tuneBasemap(map: MapLibreMap) {
  map.setPaintProperty("background", "background-color", "#f1f0eb");
  map.setPaintProperty("water", "fill-color", "#dde2e4");
  // One label per place, in Latin script, instead of two stacked names.
  for (const layer of map.getStyle().layers) {
    if (layer.type === "symbol" && /^(label_|water_name)/.test(layer.id)) {
      map.setLayoutProperty(layer.id, "text-field", [
        "coalesce",
        ["get", "name_en"],
        ["get", "name:en"],
        ["get", "name:latin"],
        ["get", "name"],
      ]);
    }
  }
}

function addPredictionLayers(map: MapLibreMap) {
  map.addSource("distribution", { type: "geojson", data: EMPTY });
  map.addSource("error-line", { type: "geojson", data: EMPTY });

  // Insert below place labels so names stay readable over the heat.
  const beforeId = map.getLayer("label_other") ? "label_other" : undefined;
  map.addLayer(
    {
      id: "distribution-heat",
      type: "heatmap",
      source: "distribution",
      paint: {
        "heatmap-weight": ["get", "weight"],
        "heatmap-intensity": ["interpolate", ["linear"], ["zoom"], 0, 1.1, 6, 2],
        "heatmap-radius": ["interpolate", ["exponential", 2], ["zoom"], 0, 26, 4, 95, 8, 320],
        "heatmap-opacity": 0.8,
        "heatmap-color": [
          "interpolate",
          ["linear"],
          ["heatmap-density"],
          0, "rgba(217, 72, 31, 0)",
          0.15, "rgba(240, 160, 110, 0.35)",
          0.45, "rgba(226, 100, 55, 0.65)",
          0.8, "rgba(217, 72, 31, 0.85)",
          1, "rgba(150, 40, 10, 0.95)",
        ],
      },
    },
    beforeId,
  );
  map.addLayer({
    id: "error-line",
    type: "line",
    source: "error-line",
    layout: { "line-cap": "round" },
    paint: { "line-color": "#16181a", "line-width": 1.25, "line-dasharray": [2, 2.5] },
  });
}

function pinElement(rank: number, place: string, onActivate: Props["onActivate"]) {
  // MapLibre positions the root element with a transform, so effects go on
  // the inner button and the root is left alone.
  const root = document.createElement("div");
  root.className = styles.pinRoot;
  root.dataset.rank = String(rank);
  const button = document.createElement("button");
  button.type = "button";
  button.className = styles.pin;
  button.textContent = String(rank + 1);
  button.setAttribute("aria-label", `Guess ${rank + 1}: ${place}`);
  button.addEventListener("mouseenter", () => onActivate(rank));
  button.addEventListener("mouseleave", () => onActivate(null));
  button.addEventListener("focus", () => onActivate(rank));
  button.addEventListener("blur", () => onActivate(null));
  root.append(button);
  return root;
}

function actualElement() {
  const el = document.createElement("div");
  el.className = styles.actual;
  el.innerHTML = `<span class="${styles.actualRing}"></span><span class="${styles.actualLabel}">Actual</span>`;
  return el;
}

export default function MapView({ prediction, actual, active, onActivate }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const libRef = useRef<MapLibre | null>(null);
  const markers = useRef<Marker[]>([]);
  const [ready, setReady] = useState(false);
  const onActivateRef = useRef(onActivate);

  useEffect(() => {
    onActivateRef.current = onActivate;
  }, [onActivate]);

  // Create the map once.
  useEffect(() => {
    let cancelled = false;
    let map: MapLibreMap | undefined;

    (async () => {
      const maplibre = await import("maplibre-gl");
      if (cancelled || !container.current) return;
      maplibre.setWorkerUrl(new URL("/vendor/maplibre-gl-worker.mjs", window.location.href).href);
      libRef.current = maplibre;
      map = new maplibre.Map({
        container: container.current,
        style: STYLE_URL,
        center: [15, 25],
        zoom: 1.9,
        attributionControl: { compact: true },
      });
      map.addControl(new maplibre.NavigationControl({ showCompass: false }), "top-right");
      map.on("style.load", () => {
        if (!map) return;
        map.setProjection({ type: "globe" });
        tuneBasemap(map);
        addPredictionLayers(map);
        mapRef.current = map;
        setReady(true);
      });
    })();

    return () => {
      cancelled = true;
      markers.current.forEach((m) => m.remove());
      markers.current = [];
      map?.remove();
      mapRef.current = null;
      setReady(false);
    };
  }, []);

  // Draw a new prediction: heatmap, numbered pins, actual location, camera.
  useEffect(() => {
    const map = mapRef.current;
    const maplibre = libRef.current;
    if (!ready || !map || !maplibre) return;

    markers.current.forEach((m) => m.remove());
    markers.current = [];

    const distribution = map.getSource<GeoJSONSource>("distribution");
    const errorLine = map.getSource<GeoJSONSource>("error-line");
    if (!prediction) {
      distribution?.setData(EMPTY);
      errorLine?.setData(EMPTY);
      return;
    }

    const maxP = prediction.distribution[0]?.probability ?? 1;
    distribution?.setData({
      type: "FeatureCollection",
      features: prediction.distribution.map(({ cell, probability }) => ({
        type: "Feature",
        properties: { weight: probability / maxP },
        geometry: { type: "Point", coordinates: [cell.lon, cell.lat] },
      })),
    });

    // Add pins from last to first so the top guess sits on top.
    [...prediction.guesses].reverse().forEach((guess) => {
      const rank = prediction.guesses.indexOf(guess);
      const el = pinElement(rank, guess.cell.place, (i) => onActivateRef.current(i));
      markers.current.push(
        new maplibre.Marker({ element: el }).setLngLat([guess.cell.lon, guess.cell.lat]).addTo(map),
      );
    });

    const top = prediction.guesses[0]?.cell;
    if (actual && top) {
      markers.current.push(
        new maplibre.Marker({ element: actualElement() }).setLngLat([actual.lon, actual.lat]).addTo(map),
      );
      errorLine?.setData({
        type: "Feature",
        properties: {},
        geometry: { type: "LineString", coordinates: greatCircle(top, actual) },
      });
    } else {
      errorLine?.setData(EMPTY);
    }

    const bounds = new maplibre.LngLatBounds();
    prediction.guesses.forEach(({ cell }) => bounds.extend([cell.lon, cell.lat]));
    if (actual) bounds.extend([actual.lon, actual.lat]);
    map.fitBounds(bounds, { padding: { top: 110, bottom: 90, left: 90, right: 90 }, maxZoom: 5, duration: 1400 });
  }, [ready, prediction, actual]);

  // Highlight the active pin.
  useEffect(() => {
    markers.current.forEach((marker) => {
      const el = marker.getElement();
      if (el.dataset.rank === undefined) return;
      el.toggleAttribute("data-active", Number(el.dataset.rank) === active);
    });
  }, [active, prediction]);

  return <div ref={container} className={styles.map} aria-label="Map of guesses" role="region" />;
}

