// Vite config for the web app (https://vite.dev/config/).
// - `npm run build`        -> dist/ for GitHub Pages (relative base so it works under /<repo>/)
// - `npm run build:single` -> dist-single/index.html with every asset inlined (vite-plugin-singlefile),
//   used for the claude.ai artifact, which serves one self-contained HTML document.
// - Vitest reads the `test` block (https://vitest.dev/config/).
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vitest/config";
import { viteSingleFile } from "vite-plugin-singlefile";

export default defineConfig(({ mode }) => ({
  base: "./",
  plugins: [svelte(), ...(mode === "single" ? [viteSingleFile()] : [])],
  build: {
    outDir: mode === "single" ? "dist-single" : "dist",
    chunkSizeWarningLimit: 4000, // the model bundle (weights + checkpoints) is a deliberate ~1-2 MB JSON chunk
  },
  resolve: process.env.VITEST ? { conditions: ["browser"] } : undefined,
  test: {
    include: ["tests/unit/**/*.test.ts"],
    environment: "node",
  },
}));
