import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright-core";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const chromePath =
  process.env.CHROME_PATH ??
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const root =
  process.env.DIMO_RUN_DIR ??
  resolve(scriptDir, "../dimo-high-frame-repair-run-20260802");
const pagePath = `${root}/qa/chromium-test.html`;
const outputPath = `${root}/qa/chromium-memory-report.json`;
const buildReport = JSON.parse(
  readFileSync(`${root}/qa/complete-row-build.json`, "utf8"),
);
const profilePath =
  process.env.DIMO_PROFILE_DIR ??
  `${tmpdir()}/dimo-high-frame-memory-${process.pid}`;
const animationLoopMs = 24834;

function sampleProcessTree() {
  const rows = execFileSync("ps", ["-axo", "pid=,ppid=,rss=,command="], {
    encoding: "utf8",
  })
    .trim()
    .split("\n")
    .map((line) => {
      const match = line.match(/^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/);
      return match
        ? {
            pid: Number(match[1]),
            ppid: Number(match[2]),
            rssKb: Number(match[3]),
            command: match[4],
          }
        : null;
    })
    .filter(Boolean);
  const rootProcess = rows.find(
    (row) =>
      row.command.includes("Google Chrome") &&
      row.command.includes(`--user-data-dir=${profilePath}`),
  );
  if (!rootProcess) {
    throw new Error("Could not locate isolated Chromium");
  }
  const pids = new Set([rootProcess.pid]);
  let changed = true;
  while (changed) {
    changed = false;
    for (const row of rows) {
      if (pids.has(row.ppid) && !pids.has(row.pid)) {
        pids.add(row.pid);
        changed = true;
      }
    }
  }
  const members = rows.filter((row) => pids.has(row.pid));
  return {
    processCount: members.length,
    rssBytes: members.reduce((sum, row) => sum + row.rssKb * 1024, 0),
  };
}

const context = await chromium.launchPersistentContext(profilePath, {
  executablePath: chromePath,
  headless: true,
  viewport: { width: 1152, height: 208 },
  deviceScaleFactor: 1,
  args: ["--allow-file-access-from-files"],
});

try {
  const page = context.pages()[0] ?? (await context.newPage());
  await page.goto(pathToFileURL(pagePath).href, { waitUntil: "load" });
  await page.waitForTimeout(3000);
  const warmup = sampleProcessTree();
  await page.waitForTimeout(animationLoopMs);
  const afterOneFullLoop = sampleProcessTree();
  await page.waitForTimeout(animationLoopMs);
  const afterTwoFullLoops = sampleProcessTree();
  const loopToLoopGrowthBytes =
    afterTwoFullLoops.rssBytes - afterOneFullLoop.rssBytes;
  const allowedGrowthBytes = 16 * 1024 * 1024;
  const report = {
    ok: loopToLoopGrowthBytes <= allowedGrowthBytes,
    renderer: "Google Chrome via Playwright",
    petInstances: 6,
    animationLoopMs,
    animationFrameCount: buildReport.frameCount,
    samples: { warmup, afterOneFullLoop, afterTwoFullLoops },
    loopToLoopGrowthBytes,
    allowedGrowthBytes,
    extraJavaScriptAnimationTimer: false,
  };
  await writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`);
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  if (!report.ok) {
    process.exitCode = 1;
  }
} finally {
  await context.close();
}
