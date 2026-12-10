import { defineConfig, devices } from "@playwright/test";

// Tests for the screens. They run against the Vite dev server, and each test answers every
// /api call itself, so they need no backend, no key and no model. The walk-through against a
// running app is separate and is run by hand: see e2e/walkthrough.cjs.
//
//   npx playwright install chromium     (once per machine)
//   npm run test:e2e
export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.spec.ts",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: [["list"]],
  use: {
    baseURL: "http://localhost:5173",
    trace: "retain-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: "npm run dev -- --strictPort",
    url: "http://localhost:5173",
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
