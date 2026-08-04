import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright-core";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const chromePath =
  process.env.CHROME_PATH ??
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const root = process.env.DIMO_RUN_DIR ?? scriptDir;
const pagePath = `${root}/qa/chromium-test.html`;
const outputDir = `${root}/qa/chromium-captures`;
const planPath = `${root}/qa/chromium-capture-plan.json`;
const timeline = [
  ["rest", 2300, 1],
  ["idle", 1440, 12],
  ["waving", 960, 8],
  ["rest", 2200, 1],
  ["jumping", 1200, 10],
  ["waiting", 1440, 12],
  ["rest", 2200, 1],
  ["running", 1440, 12],
  ["running-right", 1920, 16],
  ["running-left", 1920, 16],
  ["rest", 2200, 1],
  ["failed", 1920, 16],
  ["review", 1440, 12],
  ["rest", 2254, 1],
];

const samples = [];
let segmentStart = 0;
for (const [state, duration, frames] of timeline) {
  if (state === "rest") {
    samples.push({ state, timeMs: segmentStart + Math.min(300, duration / 2) });
    samples.push({ state, timeMs: segmentStart + duration - 120 });
  } else {
    const frameDuration = duration / frames;
    for (let index = 0; index < frames; index += 1) {
      samples.push({
        state,
        frameIndex: index,
        timeMs: segmentStart + (index + 0.5) * frameDuration,
      });
    }
  }
  segmentStart += duration;
}
samples.sort((left, right) => left.timeMs - right.timeMs);

await mkdir(outputDir, { recursive: true });
await writeFile(
  planPath,
  `${JSON.stringify({ timelineDurationMs: segmentStart, samples }, null, 2)}\n`,
);

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ["--allow-file-access-from-files"],
});

try {
  const page = await browser.newPage({
    viewport: { width: 1152, height: 208 },
    deviceScaleFactor: 1,
  });
  await page.goto(pathToFileURL(pagePath).href, { waitUntil: "load" });
  const startedAt = Date.now();
  for (const sample of samples) {
    const checkpoint = Math.round(sample.timeMs);
    const elapsed = Date.now() - startedAt;
    await page.waitForTimeout(Math.max(0, checkpoint - elapsed));
    await page.screenshot({
      path: `${outputDir}/background-${String(checkpoint).padStart(5, "0")}ms.png`,
      animations: "allow",
    });
  }
} finally {
  await browser.close();
}
