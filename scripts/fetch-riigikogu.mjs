// Downloads Riigikogu plenary stenograms and writes a word frequency list from them.
//
// Why this corpus. The shipped wordlist is derived from OpenSubtitles, which is the right
// register for how people talk and the wrong one for what they talk about here: it knows
// "aga" and "edu" and has never seen "rahvasaadikut", "julgeolekumaksu" or
// "kaitsevõimekuse". The segmenter rejects a split-word repair whenever the JOINED form is
// absent from the list, and on one measured episode that was 2,213 rejections against 15
// repairs. Parliamentary stenograms are the same formal register as the news and press
// conferences this extension is pointed at, they are public, and they are proofread - so
// unlike an ASR-derived corpus they do not teach the list the machine's own mistakes.
//
// Run it with:  node scripts/fetch-riigikogu.mjs --start 2025-09-01 --end 2026-06-30
// Then merge:   npm run wordlist -- --merge experiments/wordlist/riigikogu.txt
//
// The API publishes a rate limit of one request per second per IP, so this waits between
// requests and there is no way to make it fast. A season of sittings is a few minutes.

import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { parseArgs } from "node:util";

const VERBATIMS = "https://api.riigikogu.ee/api/steno/verbatims";
// Each speech sits in its own container; everything else on the page is site chrome, and
// naive tag-stripping pulls the whole navigation menu into the corpus.
const SPEECH_BLOCK = /<div[^>]*class="[^"]*speech-area[^"]*"[^>]*>([\s\S]*?)<\/div>/gi;
const WORD = /^[a-zõäöüšž]+(?:-[a-zõäöüšž]+)*$/u;
const REQUEST_GAP_MS = 1100;

const { values } = parseArgs({
  options: {
    start: { type: "string" },
    end: { type: "string" },
    out: { type: "string", default: "experiments/wordlist/riigikogu.txt" },
    // Optional second output: one JSONL record per sitting, with the text as printed
    // rather than as counted. The frequency list lowercases and drops punctuation, which
    // is right for a lexicon and useless for a language model - the ASR emits casing and
    // punctuation natively, so a corpus without them teaches the wrong output space.
    // Per SITTING, not per speech, so prepare_corpus.py --record-documents can split
    // train/valid without leaking one debate across both sides.
    text: { type: "string" },
    "max-sessions": { type: "string", default: "400" }
  }
});

if (!values.start || !values.end) {
  throw new Error("--start and --end are required, as yyyy-mm-dd");
}
const maxSessions = Number.parseInt(values["max-sessions"], 10);
const outputPath = resolve(process.cwd(), values.out);

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

async function get(url) {
  const response = await fetch(url, { headers: { accept: "application/json,text/html" } });
  if (!response.ok) {
    throw new Error(`${url} -> ${response.status} ${response.statusText}`);
  }
  return response.text();
}

// The API answers with metadata and a link per sitting; the text itself lives on the page.
console.log(`Listing sittings ${values.start} .. ${values.end}`);
const listing = JSON.parse(await get(`${VERBATIMS}?startDate=${values.start}&endDate=${values.end}`));
const links = listing.map((entry) => entry.link).filter(Boolean).slice(0, maxSessions);
console.log(`  ${listing.length} sittings, taking ${links.length}`);
if (links.length === 0) {
  throw new Error("No sittings in that range - the Riigikogu sits roughly September to June.");
}

const counts = new Map();
const documents = [];
let words = 0;
let failed = 0;

for (const [index, link] of links.entries()) {
  await sleep(REQUEST_GAP_MS);
  let html;
  try {
    html = await get(link);
  } catch (error) {
    failed += 1;
    console.warn(`  [${index + 1}/${links.length}] ${link} FAILED: ${error.message}`);
    continue;
  }
  let sessionWords = 0;
  const speeches = [];
  for (const block of html.matchAll(SPEECH_BLOCK)) {
    const spoken = block[1]
      .replace(/<[^>]+>/g, " ")
      .replace(/&nbsp;/g, " ")
      .replace(/&quot;/g, '"')
      .replace(/&amp;/g, "&")
      .replace(/&[a-z]+;/g, " ")
      .replace(/\s+/g, " ")
      .trim();
    if (spoken) {
      speeches.push(spoken);
    }
    for (const token of spoken.toLowerCase().split(/[^a-zõäöüšž-]+/u)) {
      const word = token.replace(/^-+|-+$/g, "");
      if (word.length > 1 && WORD.test(word)) {
        counts.set(word, (counts.get(word) ?? 0) + 1);
        sessionWords += 1;
      }
    }
  }
  if (values.text && speeches.length > 0) {
    documents.push({ id: link.replace(/.*\//, ""), text: speeches.join(" ") });
  }
  words += sessionWords;
  if ((index + 1) % 10 === 0 || index === links.length - 1) {
    console.log(`  [${index + 1}/${links.length}] ${words.toLocaleString()} words, ${counts.size.toLocaleString()} forms`);
  }
}

if (values.text) {
  const textPath = resolve(process.cwd(), values.text);
  await mkdir(dirname(textPath), { recursive: true });
  await writeFile(textPath, documents.map((document) => `${JSON.stringify(document)}\n`).join(""), "utf8");
  console.log(`Wrote ${documents.length} sitting documents to ${textPath}`);
}

const sorted = [...counts.keys()].sort();
await mkdir(dirname(outputPath), { recursive: true });
await writeFile(outputPath, sorted.map((word) => `${word} ${counts.get(word)}\n`).join(""), "utf8");

// Same check the OpenSubtitles builder makes, for the same reason: a list that cannot see
// a quarter of Estonian looks completely normal until something counts.
const withDiacritics = sorted.filter((word) => /[õäöüšž]/u.test(word)).length;
const share = sorted.length ? withDiacritics / sorted.length : 0;
console.log(`\nWrote ${sorted.length.toLocaleString()} forms from ${words.toLocaleString()} words to ${outputPath}`);
console.log(`  sittings fetched: ${links.length - failed}/${links.length}`);
console.log(`  with Estonian diacritics: ${withDiacritics} (${(share * 100).toFixed(1)}%)`);
if (share < 0.1) {
  throw new Error(`Only ${(share * 100).toFixed(1)}% of forms carry a diacritic - the encoding is mangled.`);
}
