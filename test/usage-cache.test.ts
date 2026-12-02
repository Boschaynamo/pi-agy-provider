import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  fetchAgyUsage,
  formatAgyUsageReport,
  formatUsageAge,
  prewarmAgyUsage,
  readCachedAgyUsage,
  USAGE_CACHE_FRESH_MS,
  USAGE_PREWARM_STALE_MS,
  usageCacheFile,
  usageQuotaTone,
  writeCachedAgyUsage,
  type AgyUsageReport,
} from "../lib/usage.ts";
import { AgyUsagePickerView } from "../src/usage-ui.ts";

const SAMPLE_USAGE_JSON = JSON.stringify({
  conversation_id: "",
  status: "SUCCESS",
  command: {
    name: "usage",
    data: {
      groups: [
        {
          name: "Gemini Models",
          buckets: [
            {
              id: "gemini-5h",
              name: "Five Hour Limit Remaining",
              window: "5h",
              remaining_fraction: 0.88,
              reset_time: "2026-12-02T14:00:00Z",
            },
          ],
        },
      ],
    },
  },
});

const SAMPLE_REPORT: AgyUsageReport = {
  groups: [
    {
      name: "Gemini Models",
      buckets: [
        {
          id: "gemini-5h",
          name: "Five Hour Limit Remaining",
          window: "5h",
          remainingFraction: 0.88,
          resetTime: "2026-12-02T14:00:00Z",
        },
      ],
    },
  ],
};

function createMockTheme() {
  return {
    fg: (_token: string, text: string) => text,
    bg: (_token: string, text: string) => text,
    bold: (text: string) => text,
  } as any;
}

test("usageCacheFile follows dynamic PI_CODING_AGENT_DIR and round-trips safely", async (t) => {
  const dir = await mkdtemp(path.join(tmpdir(), "agy-usage-cache-"));
  const prev = process.env.PI_CODING_AGENT_DIR;
  process.env.PI_CODING_AGENT_DIR = dir;
  t.after(async () => {
    if (prev === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = prev;
    await rm(dir, { recursive: true, force: true });
  });

  const expectedPath = path.join(dir, "antigravity", "usage-cache.json");
  assert.equal(usageCacheFile(), expectedPath);
  assert.equal(readCachedAgyUsage(expectedPath), undefined);

  const now = 1_796_000_000_000;
  writeCachedAgyUsage(SAMPLE_REPORT, now, expectedPath);
  const loaded = readCachedAgyUsage(expectedPath);
  assert.ok(loaded);
  assert.equal(loaded.fetchedAt, now);
  assert.equal(loaded.report.groups[0]?.buckets[0]?.remainingFraction, 0.88);

  // Corrupt JSON returns undefined instead of throwing.
  await writeFile(expectedPath, "{not-json", "utf8");
  assert.equal(readCachedAgyUsage(expectedPath), undefined);

  assert.equal(formatUsageAge(now - 3_000, now), "just now");
  assert.equal(formatUsageAge(now - 24_000, now), "24s ago");
  assert.equal(formatUsageAge(now - 180_000, now), "3m ago");
  assert.equal(formatUsageAge(now - 7_200_000, now), "2h ago");
});

test("fetchAgyUsage deduplicates concurrent in-flight calls and persists shared cache", async (t) => {
  const dir = await mkdtemp(path.join(tmpdir(), "agy-usage-sf-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const cachePath = path.join(dir, "usage-cache.json");

  let execCount = 0;
  let releaseExec!: () => void;
  const execGate = new Promise<void>((resolve) => {
    releaseExec = resolve;
  });

  const execFileOverride = (
    _file: string,
    _args: readonly string[],
    _opts: unknown,
    cb: (error: Error | null, stdout: string, stderr: string) => void,
  ) => {
    execCount += 1;
    void execGate.then(() => cb(null, SAMPLE_USAGE_JSON, ""));
  };

  const p1 = fetchAgyUsage({ cachePath, execFileOverride });
  const p2 = fetchAgyUsage({ cachePath, execFileOverride });
  releaseExec();

  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(execCount, 1, "two concurrent fetchAgyUsage calls should share one agy spawn");
  assert.equal(r1.groups[0]?.buckets[0]?.remainingFraction, 0.88);
  assert.equal(r2.groups[0]?.buckets[0]?.remainingFraction, 0.88);

  const persisted = readCachedAgyUsage(cachePath);
  assert.ok(persisted);
  assert.equal(persisted.report.groups[0]?.buckets[0]?.remainingFraction, 0.88);
});

test("prewarmAgyUsage skips fresh cache and cross-process lock, and refreshes stale cache", async (t) => {
  const dir = await mkdtemp(path.join(tmpdir(), "agy-usage-pw-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const cachePath = path.join(dir, "usage-cache.json");
  const lockPath = `${cachePath}.lock`;

  let execCount = 0;
  const execFileOverride = (
    _file: string,
    _args: readonly string[],
    _opts: unknown,
    cb: (error: Error | null, stdout: string, stderr: string) => void,
  ) => {
    execCount += 1;
    cb(null, SAMPLE_USAGE_JSON, "");
  };

  const now = Date.now();
  // 1. Fresh cache (< USAGE_PREWARM_STALE_MS) -> skip without spawning agy.
  writeCachedAgyUsage(SAMPLE_REPORT, now - 10_000, cachePath);
  const skippedFresh = await prewarmAgyUsage({ cachePath, execFileOverride, now });
  assert.equal(skippedFresh, false);
  assert.equal(execCount, 0);

  // 2. Stale cache + active cross-process lock -> skip.
  writeCachedAgyUsage(SAMPLE_REPORT, now - USAGE_PREWARM_STALE_MS - 5_000, cachePath);
  await mkdir(dir, { recursive: true });
  await writeFile(lockPath, String(process.pid), "utf8");
  const skippedLocked = await prewarmAgyUsage({ cachePath, execFileOverride, now });
  assert.equal(skippedLocked, false);
  assert.equal(execCount, 0);

  // 3. Stale cache + no lock -> runs once and updates cache timestamp.
  await rm(lockPath, { force: true });
  const warmed = await prewarmAgyUsage({ cachePath, execFileOverride, now });
  assert.equal(warmed, true);
  assert.equal(execCount, 1);
  const updated = readCachedAgyUsage(cachePath);
  assert.ok(updated && updated.fetchedAt >= now);
});

test("AgyUsagePickerView renders stale cache immediately and live-updates when refresh completes", async () => {
  const now = Date.now();
  const staleEntry = {
    report: SAMPLE_REPORT,
    fetchedAt: now - USAGE_CACHE_FRESH_MS - 30_000,
  };
  const freshReport: AgyUsageReport = {
    groups: [
      {
        name: "Gemini Models",
        buckets: [
          {
            id: "gemini-5h",
            name: "Five Hour Limit Remaining",
            window: "5h",
            remainingFraction: 0.72,
            resetTime: "2026-12-02T14:00:00Z",
          },
        ],
      },
    ],
  };

  let renderCount = 0;
  let resolveFetch!: (report: AgyUsageReport) => void;
  const fetchPromise = new Promise<AgyUsageReport>((resolve) => {
    resolveFetch = resolve;
  });

  let closed = false;
  const view = new AgyUsagePickerView(
    { requestRender: () => { renderCount += 1; } } as any,
    createMockTheme(),
    staleEntry,
    async () => fetchPromise,
    () => { closed = true; },
    { now: () => now },
  );

  // Opens immediately with stale cached report (88% left) + refreshing indicator.
  const initialLines = view.render(90).join("\n");
  assert.ok(initialLines.includes("88% left"), `expected cached 88% immediately, got:\n${initialLines}`);
  assert.ok(initialLines.includes("refreshing…"), `expected refreshing indicator, got:\n${initialLines}`);

  // When background refresh finishes, view updates live to 72% left.
  resolveFetch(freshReport);
  await new Promise((r) => setTimeout(r, 10));
  const updatedLines = view.render(90).join("\n");
  assert.ok(updatedLines.includes("72% left"), `expected refreshed 72% left, got:\n${updatedLines}`);
  assert.ok(!updatedLines.includes("refreshing…"));
  assert.ok(renderCount >= 1);

  view.handleInput("q");
  assert.equal(closed, true);
  view.dispose();
});

test("usage formatting puts `in <remaining>` before `(<date>)`, hides epoch-0 resets, and colors low quota red", () => {
  const now = new Date("2026-12-02T04:00:00Z");
  const report: AgyUsageReport = {
    groups: [
      {
        name: "Gemini Models",
        buckets: [
          {
            id: "gemini-5h",
            name: "Five Hour Limit Remaining",
            window: "5h",
            remainingFraction: 0.15,
            resetTime: "2026-12-02T07:46:00Z",
          },
          {
            id: "gemini-weekly",
            name: "Weekly Limit Remaining",
            window: "weekly",
            remainingFraction: 0.42,
            resetTime: "2026-12-08T06:06:00Z",
          },
        ],
      },
      {
        name: "Claude and GPT models",
        buckets: [
          {
            id: "3p-5h",
            name: "Five Hour Limit Remaining",
            window: "5h",
            remainingFraction: 1,
            resetTime: "1970-01-01T00:00:00Z",
          },
        ],
      },
    ],
  };

  assert.equal(usageQuotaTone(0.8), "success");
  assert.equal(usageQuotaTone(0.42), "warning");
  assert.equal(usageQuotaTone(0.15), "error");
  assert.equal(usageQuotaTone(0.2), "error");

  const plain = formatAgyUsageReport(report, now);
  assert.match(plain, /resets in 3h 46m \([^)]+\)/);
  assert.match(plain, /resets in 6d 2h \([^)]+Dec\)/);
  assert.ok(!plain.includes("1 Jan"), `epoch-0 resetTime should be omitted, got:\n${plain}`);

  // Tagged mock theme verifies distinct colors for `in ...` vs `(date)` and red bar for <=20%.
  const taggedTheme = {
    fg: (token: string, text: string) => `<${token}>${text}</${token}>`,
    bg: (_token: string, text: string) => text,
    bold: (text: string) => `<b>${text}</b>`,
  } as any;
  const view = new AgyUsagePickerView(
    { requestRender() {} } as any,
    taggedTheme,
    { report, fetchedAt: now.getTime() },
    async () => report,
    () => {},
    { now: () => now.getTime() },
  );
  const rendered = view.render(220).join("\n");
  assert.ok(rendered.includes("<error>███</error>"), "15% bucket bar should use error (red) tone");
  assert.ok(rendered.includes("<b><error>15% left</error></b>"), "15% label should be bold red");
  assert.ok(rendered.includes("<warning>████████</warning>"), "42% bucket bar should use warning tone");
  assert.ok(rendered.includes("<success>████████████████████</success>"), "100% bucket bar should use success tone");
  assert.ok(
    rendered.includes("<accent>in 3h 46m</accent> <dim>("),
    `expected distinct accent/dim colors for countdown vs date, got:\n${rendered}`,
  );
  view.dispose();
});
