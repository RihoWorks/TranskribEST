// Runs the SRT builder that is actually in overlay.ts - lifted from the source and
// transpiled, not re-implemented - over a real export, and prints the cues as JSON.
import { fileURLToPath } from "node:url";
import { readFileSync, writeFileSync } from "node:fs";
import { transformSync } from "esbuild";
// Resolved from this file, so the checkout can be moved or cloned anywhere.
const ROOT = fileURLToPath(new URL("../../../", import.meta.url)).replace(/\\/g, "/").replace(/\/$/, "");

const SRC = `${ROOT}/src/content/overlay.ts`;
const source = readFileSync(SRC, "utf8");

function take(name) {
  const start = source.indexOf(`function ${name}(`);
  if (start < 0) throw new Error(`missing ${name}`);
  // The body brace, not the one opening an inline return type - only the body's is
  // followed by a newline.
  let depth = 0, i = source.indexOf("{\n", start);
  for (let j = i; j < source.length; j += 1) {
    if (source[j] === "{") depth += 1;
    else if (source[j] === "}") {
      depth -= 1;
      if (depth === 0) return source.slice(start, j + 1);
    }
  }
  throw new Error(`unbalanced ${name}`);
}

const consts = [...source.matchAll(/^const SRT_[A-Z_]+ = .+;$/gm)].map((m) => m[0]).join("\n");
if (!consts.includes("SRT_LEAD_MS")) throw new Error("constants not found");

const module = `
${consts}
let finalLines = [];
export function load(lines) { finalLines = lines; }
${take("srtCues")}
${take("wrapSubtitle")}
${take("srtTime")}
export function build() {
  return srtCues().map((cue) => ({ start: cue.startMs, end: cue.endMs, text: cue.text,
    line: srtTime(cue.startMs) + " --> " + srtTime(cue.endMs) }));
}
`;
const js = transformSync(module, { loader: "ts", format: "esm" }).code;
writeFileSync("shipped_srt.mjs", js);

const { load, build } = await import("./shipped_srt.mjs");
const exportPath = process.argv[2];
const data = JSON.parse(readFileSync(exportPath, "utf8"));
load(data.lines.map((l) => ({ atMs: l.startMs, endMs: l.endMs, text: l.text, speakerLabel: l.speaker })));
const cues = build();
writeFileSync("shipped_cues.json", JSON.stringify(cues));
console.log(`${cues.length} cues from ${exportPath}`);
console.log(cues.slice(0, 3).map((c) => `${c.line}\n${c.text}`).join("\n\n"));
