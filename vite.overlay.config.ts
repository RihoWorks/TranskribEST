// The content script, built on its own as a self-contained IIFE.
//
// It has to be: the background injects it with chrome.scripting.executeScript({ files }),
// which loads a CLASSIC script, and a classic script cannot `import`. Everything else the
// extension ships is a module - the service worker is declared "type": "module", and the
// offscreen and info pages carry <script type="module"> - so only this one entry has the
// constraint, and one Rollup build cannot emit two formats.
//
// Kept as its own build rather than as a rule inside the main one because the failure it
// prevents is invisible until runtime. As long as overlay.ts imported nothing that another
// entry also imported, the main build happened to emit a standalone file and everything
// worked. On 2026-08-22 the panel started importing VOICE_STORE_WARN_ABOVE from
// background/voice-limits.ts - a module the service worker also imports - so Rollup
// hoisted it into a shared chunk, overlay.js gained an import statement, and the panel
// died with "Cannot use import statement outside a module" on every page. Nothing in the
// build said a word. assertSelfContained() below is the check that now does.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";

// The whole point of this config, asserted rather than assumed. A bundle that reaches for
// another file is not injectable, and finding that out from a broken recording is far too
// late - the panel is what the user sees, so its failure looks like the extension itself
// being dead.
function assertSelfContained(): Plugin {
  return {
    name: "assert-overlay-self-contained",
    closeBundle() {
      const path = "dist/assets/overlay.js";
      const code = readFileSync(path, "utf8");
      // Rollup writes them at the very top, and an IIFE bundle must have none at all.
      const offending = /(^|\n)\s*(import[\s{*"']|export[\s{*])/.exec(code);
      if (offending) {
        throw new Error(
          `${path} is not self-contained: it carries a top-level ${offending[2].trim()} statement. ` +
            "The content script is injected as a classic script and cannot use modules. " +
            "Something it imports is now shared with another entry - see vite.overlay.config.ts."
        );
      }
    }
  };
}

export default defineConfig({
  publicDir: false,
  esbuild: {
    pure: ["console.debug", "console.log", "console.info"]
  },
  plugins: [assertSelfContained()],
  build: {
    emptyOutDir: false,
    sourcemap: false,
    rollupOptions: {
      input: resolve(__dirname, "src/content/overlay.ts"),
      output: {
        // No shared chunks are possible with one entry, and iife leaves nothing to import.
        format: "iife",
        entryFileNames: "assets/overlay.js",
        assetFileNames: "assets/[name][extname]"
      }
    }
  }
});
