import { readFile, mkdir, readdir, unlink, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright-core";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const root = process.env.DIMO_RUN_DIR ?? scriptDir;
const chromePath =
  process.env.CHROME_PATH ??
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const report = JSON.parse(await readFile(`${root}/qa/frame-stable-build-report.json`, "utf8"));
const outputDir = `${root}/qa/chromium-captures`;
const planPath = `${root}/qa/chromium-capture-plan.json`;

const targeted = new Set([
  "review:27", "review:28", "review:29", "review:30", "review:31", "review:32", "review:33", "review:34",
  "waiting:27", "waiting:28", "waiting:29", "waiting:30", "waiting:31", "waiting:32", "waiting:33", "waiting:34", "waiting:35", "waiting:36",
]);
const samples = report.timeline.filter((item) =>
  item.state === "rest" || item.cellIndex % 4 === 0 || targeted.has(`${item.state}:${item.cellIndex}`),
).map((item) => ({
  state: item.state,
  frameIndex: item.cellIndex,
  timeMs: Math.floor((item.startMs + item.endMs) / 2),
}));

await mkdir(outputDir, { recursive: true });
for (const name of await readdir(outputDir)) {
  if (name.startsWith("background-") && name.endsWith("ms.png")) await unlink(`${outputDir}/${name}`);
}
await writeFile(planPath, `${JSON.stringify({ timelineDurationMs: report.durationMs, samples }, null, 2)}\n`);

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ["--allow-file-access-from-files"],
});
try {
  const page = await browser.newPage({ viewport: { width: 1152, height: 208 }, deviceScaleFactor: 1 });
  await page.goto(pathToFileURL(`${root}/qa/chromium-test.html`).href, { waitUntil: "load" });
  const startedAt = Date.now();
  for (const sample of samples) {
    const elapsed = Date.now() - startedAt;
    await page.waitForTimeout(Math.max(0, sample.timeMs - elapsed));
    await page.screenshot({
      path: `${outputDir}/background-${String(sample.timeMs).padStart(5, "0")}ms.png`,
      animations: "allow",
    });
  }
} finally {
  await browser.close();
}
