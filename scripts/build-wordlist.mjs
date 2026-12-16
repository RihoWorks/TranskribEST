// Builds public/wordlist/et.txt - the Estonian word frequency list the segmenter
// worker uses to weld back words the ASR split in two ("So ome" -> Soome).
//
// Run it with:  npm run wordlist
//
// Source: hermitdave/FrequencyWords, Estonian list derived from OpenSubtitles. Its code is
// MIT but the lists are CC BY-SA 4.0, and the Riigikogu stenograms that --merge adds are
// CC BY-SA 3.0, so the file this writes is CC BY-SA 4.0 (NOTICE.md).
// Spoken register, which matches transcription better than a written corpus would.
//
// The count cutoff is a size dial, not a quality filter - at count 1 the list still
// holds legitimate compounds and at count 5 it still holds foreign names. Precision
// comes from the join rule in the worker, not from this list. 5 keeps it at ~224k
// forms / ~3 MB with counts, which measured slightly BETTER than the full 968k list:
// the long tail contains fragments ("tamise", "itsioon") that are not words, and
// those make the "is this half already a word" guard reject correct repairs.
//
// WHY THIS IS NOT A POWERSHELL SCRIPT ANY MORE. It was, and it silently produced a
// list with ZERO words containing ä, ö, ü, õ, š or ž - 177k forms that looked fine
// and left the split-word repair firing literally never, on a quarter of the
// language. Windows PowerShell 5.1 reads a .ps1 without a BOM as ANSI, so the UTF-8
// bytes of those letters in the filter's character class arrived as mojibake pairs
// and matched nothing. Nothing errored. Node has no such ambiguity: source, stdio and
// file I/O are UTF-8 throughout, so the letters below can just be letters.

import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { parseArgs } from "node:util";

const SOURCE = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/et/et_full.txt";

// Estonian letters only, whole word, optional internal hyphens (the subtitle corpus
// is full of dialogue dashes like "-ei"), at least two characters.
const WORD = /^[a-zõäöüšž]+(?:-[a-zõäöüšž]+)*$/u;

const { values } = parseArgs({
  options: {
    "min-count": { type: "string", default: "5" },
    // A second corpus to fold in, as "word count" lines - see scripts/fetch-riigikogu.mjs.
    // Subtitles know how people talk; parliament knows what they talk about here. Neither
    // alone covers a news broadcast, so this merges rather than replaces.
    merge: { type: "string" },
    out: { type: "string", default: "public/wordlist/et.txt" }
  }
});

const minCount = Number.parseInt(values["min-count"], 10);
if (!Number.isFinite(minCount) || minCount < 1) {
  throw new Error(`--min-count must be a positive integer, got ${values["min-count"]}`);
}
const outputPath = resolve(process.cwd(), values.out);

console.log(`Downloading ${SOURCE}`);
const response = await fetch(SOURCE);
if (!response.ok) {
  throw new Error(`Download failed: ${response.status} ${response.statusText}`);
}
const source = await response.text();

const words = new Map();
for (const line of source.split("\n")) {
  const [word, rawCount] = line.trim().split(" ");
  if (!word || rawCount === undefined) {
    continue;
  }
  const count = Number.parseInt(rawCount, 10);
  if (!Number.isFinite(count) || count < minCount) {
    continue;
  }
  const lower = word.toLowerCase();
  if (lower.length > 1 && WORD.test(lower)) {
    words.set(lower, count);
  }
}

if (values.merge) {
  // Counts are EVIDENCE in the segmenter's join gate, and two of its thresholds are
  // absolute (STRONG_JOIN_MIN_COUNT = 20) rather than relative. Adding a corpus of a
  // different size raw would quietly move what those numbers mean: a bigger total makes
  // 20 a lower bar, and the gate starts joining where it used to refuse.
  //
  // So each corpus is scaled to the same total before adding - one vote each, whatever
  // their sizes - and the sum is scaled back to the base total afterwards. Coverage
  // improves; the scale the thresholds were tuned against does not move.
  const mergePath = resolve(process.cwd(), values.merge);
  console.log(`Merging ${mergePath}`);
  const extra = new Map();
  for (const line of (await readFile(mergePath, "utf8")).split(/\r?\n/)) {
    const [word, rawCount] = line.trim().split(" ");
    const count = Number.parseInt(rawCount ?? "", 10);
    // Same cutoff as the base corpus, and for the same reason. Scaling gives each corpus
    // equal weight, so a form seen ONCE in the merged one lands with a count comparable to
    // a base word seen several times - and the tail this cutoff removes is fragments, not
    // vocabulary. Those matter more than their share suggests: the segmenter's
    // stranded-tail branch asks "is the tail already a word" and refuses a correct repair
    // whenever a fragment says yes.
    if (!word || !Number.isFinite(count) || count < minCount) {
      continue;
    }
    const lower = word.toLowerCase();
    if (lower.length > 1 && WORD.test(lower)) {
      extra.set(lower, (extra.get(lower) ?? 0) + count);
    }
  }
  const baseTotal = [...words.values()].reduce((sum, count) => sum + count, 0);
  const extraTotal = [...extra.values()].reduce((sum, count) => sum + count, 0);
  if (extraTotal === 0) {
    throw new Error(`${mergePath} carried no usable counts`);
  }
  const scale = baseTotal / extraTotal;
  const before = words.size;
  for (const [word, count] of extra) {
    words.set(word, (words.get(word) ?? 0) + count * scale);
  }
  const combinedTotal = [...words.values()].reduce((sum, count) => sum + count, 0);
  const rescale = baseTotal / combinedTotal;
  for (const [word, count] of words) {
    const scaled = Math.round(count * rescale);
    if (scaled >= 1) {
      words.set(word, scaled);
    } else {
      words.delete(word);
    }
  }
  console.log(`  merged corpus: ${extra.size} forms, ${extraTotal.toLocaleString()} tokens (scaled x${scale.toFixed(3)})`);
  console.log(`  new forms: ${words.size - before}, total now ${words.size}`);
}

const sorted = [...words.keys()].sort();
await mkdir(dirname(outputPath), { recursive: true });
await writeFile(outputPath, sorted.map((word) => `${word} ${words.get(word)}\n`).join(""), "utf8");

// A list that cannot see a quarter of Estonian is the exact failure this replaced, and
// it is invisible unless something checks. So check, and fail loudly.
const withDiacritics = sorted.filter((word) => /[õäöüšž]/u.test(word)).length;
const share = withDiacritics / sorted.length;
console.log(`Wrote ${sorted.length} words to ${outputPath}`);
console.log(`  with Estonian diacritics: ${withDiacritics} (${(share * 100).toFixed(1)}%)`);
if (share < 0.1) {
  throw new Error(
    `Only ${(share * 100).toFixed(1)}% of forms carry an Estonian diacritic - expected ~21%. ` +
      `Something mangled the encoding; the list is unusable.`
  );
}
