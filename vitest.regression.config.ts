import { defineConfig } from "vitest/config";

// The slow half: replays the recorded pools through the shipped clustering. Its own config
// rather than a flag, because the default run excludes these by name and vitest will not
// let a filter override an exclude.
//
// Skips itself when the pools are absent - they are 30 MB and not in the repo.
export default defineConfig({
  test: {
    include: ["src/**/*.regression.test.ts"],
    environment: "node",
    setupFiles: ["src/test-setup.ts"],
    testTimeout: 120_000
  }
});
