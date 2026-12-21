// Checks that the browser prepares photos the way training did.
//
// For each example photo, runs the model twice in a real browser: once on the
// input the browser prepared, once on the input Python's training pipeline
// prepared (from reference.py). If preparation matches, the two runs agree.
//
// Usage, with the dev server running (npm run dev):
//   node scripts/parity/check.mjs /tmp/parity [http://localhost:3000]
//
// Uses the Chrome installed on this machine through playwright-core.
//
// What to expect: the inputs differ by about 2 to 4 levels out of 255 per
// value. Training stored every photo as a re-compressed JPEG, and that step
// alone moves values by 1.3 to 1.9 levels, so an exact match is impossible.
// When the model is torn between nearby cells (say 26% vs 21%), noise this
// small can swap its first and second guess; the same swap happens between
// two Python runs that differ only by that re-compression.

import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright-core";

const [refDir, url = "http://localhost:3000"] = process.argv.slice(2);
if (!refDir) {
  console.error("usage: node scripts/parity/check.mjs <reference dir> [url]");
  process.exit(2);
}

const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage();
await page.goto(url);
await page.waitForFunction(() => "__geosense" in window, null, { timeout: 120000 });

let failed = false;
console.log("photo        pixel diff   top guess agrees   top-5 overlap   max prob diff");
for (const file of fs.readdirSync(refDir).filter((f) => f.endsWith(".bin")).sort()) {
  const name = path.basename(file, ".bin");
  const reference = fs.readFileSync(path.join(refDir, file)).toString("base64");
  const r = await page.evaluate(
    async ({ name, reference }) => {
      const { run, prepare } = window.__geosense;
      const bitmap = await createImageBitmap(await (await fetch(`/examples/${name}.jpg`)).blob());
      const browserInput = prepare(bitmap);
      const bytes = Uint8Array.from(atob(reference), (c) => c.charCodeAt(0));
      const pythonInput = new Float32Array(bytes.buffer);

      let diff = 0;
      for (let i = 0; i < browserInput.length; i++) diff += Math.abs(browserInput[i] - pythonInput[i]);

      const a = await run(browserInput);
      const b = await run(pythonInput);
      const top = (p) => Array.from(p.keys()).sort((i, j) => p[j] - p[i]).slice(0, 5);
      const ta = top(a);
      const tb = top(b);
      let maxProbDiff = 0;
      for (let i = 0; i < a.length; i++) maxProbDiff = Math.max(maxProbDiff, Math.abs(a[i] - b[i]));
      return {
        pixelDiff: diff / browserInput.length,
        topAgrees: ta[0] === tb[0],
        overlap: ta.filter((c) => tb.includes(c)).length,
        maxProbDiff,
      };
    },
    { name, reference },
  );
  // Different JPEG decoders and resizers never match bit for bit. A few
  // levels out of 255 on average is expected; a mismatch in the steps
  // (wrong crop, wrong scale) shows up as tens of levels.
  const ok = r.pixelDiff < 5 && r.overlap >= 3;
  failed ||= !ok;
  console.log(
    `${name.padEnd(12)} ${r.pixelDiff.toFixed(2).padStart(10)}   ${String(r.topAgrees).padStart(16)}   ${String(r.overlap).padStart(11)}/5   ${r.maxProbDiff.toFixed(3).padStart(13)}${ok ? "" : "   MISMATCH"}`,
  );
}
await browser.close();
process.exit(failed ? 1 : 0);
