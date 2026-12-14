import { chromium } from "playwright";
import assert from "node:assert/strict";

const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 820 },
  });
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  let requests = 0;
  await page.route("**/review/jobs", async (route) => {
    requests++;
    await route.fulfill({ status: 202, json: { job_id: "test-review" } });
  });
  await page.route("**/review/jobs/test-review", async (route) => {
    await route.fulfill({
      json: { status: "complete", result: {
        priority_indices: [2],
        evidence_seconds: [[], [], [0.8, 2.2], [], []],
        disputed_indices: [3],
        issues: [
          {
            timestamp: 0.2,
            category: "audio",
            severity: "minor",
            description: "Check the opening line.",
          },
          {
            timestamp: 1.2,
            category: "story",
            severity: "minor",
            description: "Hold the reaction.",
          },
          {
            timestamp: 2.2,
            category: "continuity",
            severity: "critical",
            description: "The cup disappears between cuts.",
          },
          {
            timestamp: 2.9,
            category: "story",
            severity: "minor",
            description: "Check the close-up.",
          },
          {
            timestamp: 3,
            category: "audio",
            severity: "minor",
            description: "Bring up the voice.",
          },
        ],
        model: "gpt-6-luna",
        elapsed_seconds: 12.5,
        warnings: ["Dialogue coverage is incomplete."],
        transcript_segments: 2,
        cost_usd: 0.004,
      } },
    });
  });
  await page.goto("http://127.0.0.1:3000");
  await page.getByText("Choose video").waitFor();
  assert.equal(await page.getByText(/API ready|Your video stays/).count(), 0);
  await page.screenshot({ path: "../tmp/ui/home.png" });
  await page.getByRole("button", { name: "How it works" }).click();
  await page.getByRole("button", { name: "Close" }).click();
  await page.locator("input").setInputFiles(process.argv[2]);
  await page.getByText(/Sampled frames and audio/).waitFor();
  await page.getByRole("button", { name: "Start review" }).click();
  await page.getByText(/2 transcribed clips/).waitFor();
  await page.getByText(/incomplete/).waitFor();
  assert.equal(await page.locator(".finding").count(), 5);
  assert.equal(await page.getByRole("button", { name: "All 5" }).getAttribute("aria-pressed"), "true");
  await page.getByRole("button", { name: "Priority 1" }).click();
  await page.locator(".finding").click();
  await page.waitForFunction(
    () =>
      !document.querySelector("video").seeking &&
      Math.abs(document.querySelector("video").currentTime - 2.2) < 0.05,
  );
  assert.equal(await page.locator(".finding").count(), 1);
  const comparison = page.getByRole("group", { name: "Compare frames" });
  await comparison.getByRole("button", { name: "00:00.800" }).click();
  await page.waitForFunction(
    () => Math.abs(document.querySelector("video").currentTime - 0.8) < 0.05,
  );
  await page.getByRole("button", { name: "All 5" }).click();
  await page.getByText("Unchecked", { exact: true }).waitFor();
  await page.getByText(/AI checks disagree/).waitFor();
  assert.equal(await page.locator(".finding").count(), 5);
  assert.equal(await page.getByText(/Press play to listen/).count(), 2);
  for (const [line, label, expected] of [
    ["Bring up the voice.", "00:03.0", 2.55],
    ["Check the opening line.", "00:00.2", 0],
  ]) {
    const finding = page.locator(".finding").filter({ hasText: line });
    await finding.click();
    await page.waitForFunction((target) => {
      const video = document.querySelector("video");
      return !video.seeking && Math.abs(video.currentTime - target) < 0.01;
    }, expected);
    assert.equal(await finding.locator("time").textContent(), label);
  }
  assert.equal(await page.getByText("Unchecked", { exact: true }).count(), 1);
  await page.getByText("Hold the reaction.").click();
  await page.getByRole("button", { name: "Priority 1" }).click();
  assert.equal(await page.locator(".finding").count(), 1);
  assert.equal(requests, 1);
  await page.screenshot({ path: "../tmp/ui/review.png" });
  await page.setViewportSize({ width: 390, height: 844 });
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page.getByText("Change video").click();
  await page.getByText("Choose video").waitFor();
  await page.screenshot({ path: "../tmp/ui/mobile.png" });
  assert.deepEqual(errors, []);
  console.log("Preview, review, seek, reset and mobile width passed.");
} finally {
  await browser.close();
}
