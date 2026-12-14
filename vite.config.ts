import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";

// dist/ is never emptied (that would wipe the multi-hundred-MB models and trip
// Chrome's file locks), so every build used to leave its hashed chunks and
// sourcemaps behind - ~109 MB of dead weight by the time this was added. Delete
// the files in dist/assets that this build did not emit; models, sherpa, vendor
// and worklets are untouched.
// Emitted by the SEPARATE overlay build (vite.overlay.config.ts), which runs after this
// one, so this build must not treat it as a leftover and delete it. Only the script: that
// build inlines the panel's CSS into it, so there is no overlay.css to keep - and an entry
// here for one would be exactly the rule that let the stale copy survive.
const OTHER_BUILD_ASSETS = new Set(["overlay.js"]);

function pruneStaleAssets(emitted: Set<string>): void {
  const assetsDir = "dist/assets";
  if (!existsSync(assetsDir)) {
    return;
  }
  let removed = 0;
  let bytes = 0;
  for (const name of readdirSync(assetsDir)) {
    // Keep only files emitted by this build. With release sourcemaps disabled,
    // old .map files must be pruned too.
    if (emitted.has(name) || OTHER_BUILD_ASSETS.has(name)) {
      continue;
    }
    const path = join(assetsDir, name);
    try {
      bytes += statSync(path).size;
      unlinkSync(path);
      removed += 1;
    } catch (error) {
      // Chrome holds a lock on the loaded extension's files; leave those be.
      console.warn(`[build] could not prune ${path}: ${(error as Error).message}`);
    }
  }
  if (removed > 0) {
    console.log(`[build] pruned ${removed} stale asset(s), ${(bytes / 1024 / 1024).toFixed(0)} MB`);
  }
}

function removeStalePath(path: string): void {
  if (!existsSync(path)) {
    return;
  }
  try {
    rmSync(path, { recursive: true, force: true });
    console.log(`[build] removed stale ${path}`);
  } catch (error) {
    // Chrome can hold locks when the unpacked extension is loaded. A locked stale
    // model is annoying but should not break a developer build.
    console.warn(`[build] could not remove stale ${path}: ${(error as Error).message}`);
  }
}

const requiredSherpaFiles = [
  "sherpa-onnx-asr.js",
  "sherpa-onnx-wasm-main-asr.js",
  "sherpa-onnx-wasm-main-asr.wasm",
  "sherpa-onnx-wasm-main-asr.data"
];

// Copies only when the destination is absent or differs in size or mtime. The sherpa
// package is 180 MB and changes about once a quarter, so copying it every build would
// dominate a build that otherwise takes a second - but never copying it is worse, which
// is what this used to do: dist/sherpa was only CHECKED for existence, so the model that
// shipped was whatever was placed there by hand, however long ago. On 2026-08-11 a
// repacked model sat in public/ through several builds while dist/ quietly kept the July
// one, and the extension was tested against the wrong package.
function copyIfChanged(from: string, to: string): boolean {
  const source = statSync(from);
  if (existsSync(to)) {
    const target = statSync(to);
    // "Source is NEWER", not "mtimes are equal". copyFileSync does not carry the
    // modification time across, so the copy is always stamped with the time it was made -
    // and an equality test would therefore find a difference on every single build and
    // copy 180 MB forever. This way the fresh copy is newer than its source and stays put.
    if (target.size === source.size && source.mtimeMs <= target.mtimeMs) {
      return false;
    }
  }
  mkdirSync(resolve(to, ".."), { recursive: true });
  copyFileSync(from, to);
  return true;
}

// ORT resolves its WASM through `new URL(..., import.meta.url)`, so Rollup emits a
// 21 MB copy into dist/assets. Both workers set `ort.env.wasm.wasmPaths` to
// /vendor/ at module top level, before any InferenceSession exists, so that copy is
// never fetched - only constructed as a URL. Dropping it halves nothing but saves
// 21 MB of the shipped package.
const ORT_WASM_RE = /^assets\/ort-wasm-.*\.wasm$/;

function copyExtensionFiles(): Plugin {
  return {
    name: "copy-extension-files",
    generateBundle(_options, bundle) {
      for (const file of Object.keys(bundle)) {
        if (ORT_WASM_RE.test(file)) {
          delete bundle[file];
          console.log(`[build] dropped ${file} (loaded from /vendor/ instead)`);
        }
      }
    },
    writeBundle(_options, bundle) {
      // Bundle keys are this build's output paths ("assets/overlay.js"); reduce to
      // bare file names so the prune can match what's on disk.
      pruneStaleAssets(new Set(Object.keys(bundle).map((file) => file.split("/").at(-1) ?? file)));

      mkdirSync("dist", { recursive: true });
      copyFileSync("manifest.json", "dist/manifest.json");
      for (const file of ["LICENSE", "NOTICE.md", "PRIVACY.md"]) {
        if (existsSync(file)) {
          copyFileSync(file, `dist/${file}`);
        }
      }
      mkdirSync("dist/icons", { recursive: true });
      for (const size of [16, 32, 48, 128]) {
        copyFileSync(`icons/icon${size}.png`, `dist/icons/icon${size}.png`);
      }

      // Both pages come out under dist/src/... and are lifted to where the manifest and
      // the panel expect them, with their asset paths made relative on the way.
      for (const [from, to] of [
        ["dist/src/offscreen/offscreen.html", "dist/offscreen/offscreen.html"],
        ["dist/src/info/info.html", "dist/info/info.html"]
      ]) {
        if (!existsSync(from)) {
          continue;
        }
        mkdirSync(resolve(to, ".."), { recursive: true });
        const html = readFileSync(from, "utf8")
          .replaceAll('src="/assets/', 'src="../assets/')
          .replaceAll('href="/assets/', 'href="../assets/');
        writeFileSync(to, html);
      }

      // ONNX Runtime Web WASM assets for the local ORT workers, bundled locally so
      // nothing loads from a CDN (the MV3 CSP blocks that). Taken from
      // onnxruntime-web, which is the runtime the workers actually use.
      const ortFiles = ["ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"];
      mkdirSync("dist/vendor", { recursive: true });
      for (const file of ortFiles) {
        copyFileSync(`node_modules/onnxruntime-web/dist/${file}`, `dist/vendor/${file}`);
      }

      // Estonian wordlist for split-word repair (npm run wordlist).
      // Warn rather than throw: without it the segmenter worker simply skips the
      // repair.
      if (existsSync("public/wordlist/et.txt")) {
        mkdirSync("dist/wordlist", { recursive: true });
        copyFileSync("public/wordlist/et.txt", "dist/wordlist/et.txt");
      } else {
        console.warn("[build] wordlist/et.txt missing - run npm run wordlist.");
      }

      mkdirSync("dist/workers", { recursive: true });
      mkdirSync("dist/worklets", { recursive: true });
      copyFileSync("public/workers/sherpa-asr.worker.js", "dist/workers/sherpa-asr.worker.js");
      copyFileSync("public/worklets/audio-capture-processor.js", "dist/worklets/audio-capture-processor.js");

      // Shown by the toolbar icon on a page the panel cannot open on (background.ts,
      // showUnavailable). Static, so it is copied rather than built.
      mkdirSync("dist/popup", { recursive: true });
      copyFileSync("public/popup/unavailable.html", "dist/popup/unavailable.html");
      copyFileSync("public/popup/unavailable.js", "dist/popup/unavailable.js");
      // Asks for the microphone for the offscreen document, which cannot (background.ts,
      // openMicPermissionPage).
      mkdirSync("dist/permission", { recursive: true });
      copyFileSync("public/permission/microphone.html", "dist/permission/microphone.html");
      copyFileSync("public/permission/microphone.js", "dist/permission/microphone.js");

      // Local ONNX models. Warn rather than throw so a code-only build works before
      // they are fetched; the workers fall back gracefully when a model is missing.
      // pyannote has no download script - it is a manual curl, see README "Setup".
      const localModels = [
        { path: "models/ecapa/voxceleb_ECAPA512_LM.onnx", fetchWith: "scripts/download_wespeaker_ecapa.ps1" },
        { path: "models/silero/silero_vad.onnx", fetchWith: "scripts/download_silero_vad.ps1" },
        { path: "models/pyannote/segmentation-3.0/onnx/model.onnx", fetchWith: "the curl in README \"Setup\"" }
      ];
      for (const model of localModels) {
        if (existsSync(`public/${model.path}`)) {
          mkdirSync(resolve(`dist/${model.path}`, ".."), { recursive: true });
          copyFileSync(`public/${model.path}`, `dist/${model.path}`);
        } else {
          console.warn(`[build] ${model.path} missing - fetch it with ${model.fetchWith}.`);
        }
      }

      removeStalePath("dist/models/scd");

      // The ASR package. Copied from public/ rather than merely checked for, so a repacked
      // or re-downloaded model reaches the extension instead of sitting in public/ while
      // dist/ keeps an older one.
      const missing = requiredSherpaFiles.filter((file) => !existsSync(`public/sherpa/zipformer-et-en/${file}`));
      if (missing.length > 0) {
        throw new Error(
          `Sherpa assets are missing from public/sherpa/zipformer-et-en: ${missing.join(", ")}. ` +
            "Fetch the model with scripts/download_taltech_et_en_model.ps1 and rebuild the WASM " +
            "package - see docs/BUILD_WASM.md."
        );
      }
      const copied = requiredSherpaFiles.filter((file) =>
        copyIfChanged(`public/sherpa/zipformer-et-en/${file}`, `dist/sherpa/zipformer-et-en/${file}`)
      );
      if (copied.length > 0) {
        console.log(`[build] sherpa package updated: ${copied.join(", ")}`);
      }
    }
  };
}

export default defineConfig({
  plugins: [copyExtensionFiles()],
  publicDir: false,
  esbuild: {
    pure: ["console.debug", "console.log", "console.info"]
  },
  build: {
    emptyOutDir: false,
    sourcemap: false,
    rollupOptions: {
      // The content script is NOT here: it is injected as a classic script and has to be
      // a self-contained IIFE, which one build cannot emit alongside these modules. See
      // vite.overlay.config.ts, which runs straight after this one.
      input: {
        background: resolve(__dirname, "src/background.ts"),
        offscreen: resolve(__dirname, "src/offscreen/offscreen.html"),
        info: resolve(__dirname, "src/info/info.html")
      },
      output: {
        entryFileNames: "assets/[name].js",
        chunkFileNames: "assets/[name].js",
        assetFileNames: "assets/[name][extname]"
      }
    }
  }
});
