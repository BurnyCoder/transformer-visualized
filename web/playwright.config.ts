// Playwright end-to-end tests (https://playwright.dev/docs/test-configuration): they build the app,
// serve it with `vite preview`, and drive it like a user (steps, generation, tabs, tour) in Chromium.
import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 60_000,
  use: { baseURL: "http://localhost:4173", trace: "retain-on-failure" },
  webServer: { command: "npm run build && npx vite preview --port 4173 --strictPort", port: 4173, reuseExistingServer: true, timeout: 120_000 },
  projects: [
    { name: "desktop", use: { browserName: "chromium", viewport: { width: 1360, height: 900 } } },
    { name: "phone", use: { browserName: "chromium", viewport: { width: 400, height: 860 } } },
  ],
});
