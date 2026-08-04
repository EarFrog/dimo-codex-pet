import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright-core";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const root = process.env.DIMO_RUN_DIR ?? scriptDir;
const chromePath =
  process.env.CHROME_PATH ??
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const outputDir = `${root}/qa/chromium-captures`;
const samples = [500, 1800, 5000, 7000, 9000, 13000, 16000, 17667, 19000, 21000, 23000, 24600];
await mkdir(outputDir, { recursive: true });
await writeFile(`${root}/qa/chromium-capture-plan.json`, `${JSON.stringify({ durationMs: 24834, samples }, null, 2)}\n`);

const browser = await chromium.launch({ executablePath: chromePath, headless: true, args: ["--allow-file-access-from-files"] });
try {
  const page = await browser.newPage({ viewport: { width: 1152, height: 208 }, deviceScaleFactor: 1 });
  await page.goto(pathToFileURL(`${root}/qa/chromium-test.html`).href, { waitUntil: "load" });
  const startedAt = Date.now();
  for (const timeMs of samples) {
    await page.waitForTimeout(Math.max(0, timeMs - (Date.now() - startedAt)));
    await page.screenshot({ path: `${outputDir}/background-${String(timeMs).padStart(5, "0")}ms.png`, animations: "allow" });
  }
} finally {
  await browser.close();
}
