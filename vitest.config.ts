import { defineConfig } from "vitest/config";

// Tests live beside the code they cover. The include list is needed: `.build/` holds the
// emscripten toolchain and its own *.test.js files, which the default glob picks up.
//
// *.regression.test.ts is excluded from the default run and has its own script. It replays
// 30 MB of recorded pools and takes half a minute, and a suite that takes half a minute
// stops being run - which would cost more than it catches.
export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
    exclude: ["**/*.regression.test.ts"],
    testTimeout: 120_000,
    environment: "node",
    setupFiles: ["src/test-setup.ts"]
  }
});
