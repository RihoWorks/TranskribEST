// How often does a word arrive in the live transcript torn in half?
//
// The symptom, from a live capture: "...üks sportlane kukub õnnetu" / "lt, see on
// austerlanna". One word, two lines, and neither half is a word. Offline decoding of the
// same pipeline settings produces none of these - so whatever causes them is in the live
// path, not in sherpa's endpointing, which is where the first investigation looked.
//
// Signature used: a line that STARTS with a short lowercase fragment that is not a real
// Estonian short word. That is what the tail of a torn word looks like once it lands at the
// head of the next line. Counting the other end (a line ending mid-word) is unreliable,
// because a line legitimately ends on any word at all.
//
// Usage: node split_words.mjs <export.json> [...]
import { readFileSync } from "node:fs";
import path from "node:path";

// Real Estonian words of one to three letters, so they are not counted as debris. Kept
// deliberately generous: over-counting fragments would invent a problem, and the point is
// to size a real one.
const REAL = new Set(
  ("a ah aa ai aga ei et ja jah ju ka kas kes kui kus küll ma me mis mu nad ning no nii nüüd oh oi oli on ons see " +
   "sa siis ta te tal tas to tu ui va vt üks ühe ka kah kõik las läks nagu ole olen oma sel seal see selle siin " +
   "siis sest sind su suu tee teil tema too tuli tõi vaid veel viis võib või ära üle üht ni ne li ta st ka pea " +
   "hea kaks kolm neli") .split(/\s+/)
);

const FRAG = /^([a-zäöüõšž]{1,3})(?=[\s,.!?;:]|$)/;

let totalLines = 0;
let totalFrags = 0;
for (const file of process.argv.slice(2)) {
  let doc;
  try {
    doc = JSON.parse(readFileSync(file, "utf8"));
  } catch {
    continue;
  }
  const lines = doc.lines ?? doc.transcript ?? doc.segments;
  if (!Array.isArray(lines)) continue;
  const hits = [];
  for (let i = 0; i < lines.length; i += 1) {
    const text = (lines[i].text ?? "").trim();
    if (!text) continue;
    const m = FRAG.exec(text);
    if (!m || REAL.has(m[1].toLowerCase())) continue;
    const prev = (lines[i - 1]?.text ?? "").trim();
    const prevTail = prev.split(/\s+/).slice(-1)[0] ?? "";
    // Only count it when the previous line ends on something the fragment could complete:
    // a word with no closing punctuation.
    if (!prev || /[.!?,;:]$/.test(prev)) continue;
    hits.push(`${prevTail} | ${text.slice(0, 34)}`);
  }
  totalLines += lines.length;
  totalFrags += hits.length;
  console.log(`${path.basename(file).padEnd(30)} ${String(lines.length).padStart(5)} lines  ${String(hits.length).padStart(3)} torn words`);
  for (const h of hits.slice(0, 6)) console.log(`      ${h}`);
}
console.log(`\ntotal: ${totalFrags} torn words in ${totalLines} lines` +
  (totalLines ? `  (${((totalFrags / totalLines) * 100).toFixed(1)}% of lines)` : ""));
