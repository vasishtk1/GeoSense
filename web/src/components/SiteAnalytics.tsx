"use client";

import { Analytics, type BeforeSendEvent } from "@vercel/analytics/next";
import { useEffect } from "react";

/**
 * Vercel page view counts, minus the owner's own visits.
 *
 * Opening any page with ?analytics=off once marks this browser, and its page
 * views are dropped from then on (?analytics=on undoes it). Only page views
 * are counted: no photos, guesses or locations are ever sent.
 */

const KEY = "geosense:skip-analytics";

function skipped(url: string) {
  try {
    const param = new URL(url).searchParams.get("analytics");
    if (param === "off") return true;
    if (param === "on") return false;
    return localStorage.getItem(KEY) === "1";
  } catch {
    return false;
  }
}

function beforeSend(event: BeforeSendEvent) {
  return skipped(event.url) ? null : event;
}

export default function SiteAnalytics() {
  useEffect(() => {
    const param = new URLSearchParams(window.location.search).get("analytics");
    if (param === "off") localStorage.setItem(KEY, "1");
    if (param === "on") localStorage.removeItem(KEY);
  }, []);

  return <Analytics beforeSend={beforeSend} />;
}
