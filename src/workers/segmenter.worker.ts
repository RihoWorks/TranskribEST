import type { TimedWord } from "../types/messages/asr";
import type { SegmenterCommand, SegmenterEvent, TextRepairDiagnostics, TextRepairJoinExample } from "../types/messages/segmenter";
import { repairLineBoundaries } from "./segmenter/line-boundaries";
import { cleanAsrText } from "./shared";

// The et-en ASR model emits punctuation and casing natively, so this stage loads no
// model of its own - it only buffers the stream and cuts it into sentences.
const MIN_TEXT_LENGTH = 2;
// Flush anyway once this many words pile up with no confirmed sentence boundary,
// so text doesn't sit buffered too long. The flush lands on a comma/clause edge.
const MAX_BUFFER_WORDS = 12;
// Keep at least this many trailing words on a forced flush so the edge word isn't
// orphaned into the next flush ("...region." | "Locked.").
const FORCE_FLUSH_TAIL_WORDS = 2;
// The last sentence boundary in a live stream is the least stable. Hold it
// briefly so the next ASR segment can confirm or revise it before it becomes UI
// output.
const LAST_SENTENCE_HOLD_MS = 800;
// Sentences shorter than this are merged forward, so stray fragments ("It.",
// "Words.") never become their own line.
const MIN_SENTENCE_WORDS = 4;

// A measured inter-batch silence this long forces a line break even without punctuation.
// Text-only rules cannot see the pause, and joining across it can mix two speakers. The
// threshold trade-off is documented in docs/TUNING.md.
const LONG_PAUSE_CUT_MS = 3000;
const WORKER_BUILD = "0.1.0-punctuate-segment";

// --- Split-word repair -------------------------------------------------------
// Streaming ASR can emit one word as two tokens. Repair only cases supported by the current
// wordlist; quality measurements belong to the offline replay in experiments/.
const WORDLIST_URL = new URL("/wordlist/et.txt", self.location.href).href;
// A real word followed by another real word is a COMPOUND the ASR wrote apart
// ("uus arenduspartner") - joining those corrupts correct text. Two shapes are
// safe instead: a head that is not a word at all (a broken stem, "lüh|idalt"), or
// a short stranded ending ("Valga|s", "ka|ardi"). The Viterbi repair below adds a
// third evidence source: word frequency, so "is tungi" can become "istungi" even
// though both visible halves are dictionary words.
const MAX_STRANDED_TAIL = 4;
// A one-letter head is too weak alone; its successor must also be a non-word.
const MIN_BROKEN_HEAD = 2;
// Closed-class Estonian endings may appear in the corpus wordlist as standalone fragments,
// so they do not veto an otherwise valid join. Genuine free words that resemble endings are
// deliberately excluded; the merged form must still exist in the wordlist.
const INFLECTIONAL_TAILS = new Set([
  // case endings
  "le", "lt", "ga", "ks", "st", "sse", "ni", "na", "id",
  // verb forms
  "da", "des", "nud", "tud", "sid", "vad", "mas", "mast", "ksid",
  // derivational and clitic
  "ne", "se", "sed", "gi", "ki"
]);
const STRONG_JOIN_MIN_COUNT = 20;
const STRONG_JOIN_RATIO = 0.75;
const SHORT_HEAD_JOIN_RATIO = 0.35;
const STRIP_RE = /[^\p{L}\p{N}\-]/gu;
// Any trailing punctuation ends the candidate: a comma is as much a boundary as a
// full stop ("tööjõu,orjatööjõuga"), and a trailing hyphen marks a suspended
// compound, which is correct Estonian - "uurimis- ja arendustegevus" must survive.
const PUNCT_END_RE = /[^\p{L}\p{N}]$/u;
const TAIL_PUNCT_RE = /[.,!?;:]+$/;
const TEXT_REPAIR_EXAMPLE_LIMIT = 50;

type WordStats = { counts: Map<string, number>; total: number };
type JoinCandidate = TextRepairJoinExample & { token: string; score: number };

let wordlist: WordStats | undefined;
let wordlistPromise: Promise<void> | undefined;
let textRepairDiagnostics: TextRepairDiagnostics = emptyTextRepairDiagnostics();

console.info("[TranskribEST] segmenter worker build", WORKER_BUILD);

// Raw words received but not yet part of a completed sentence. The
// ASR often cuts mid-sentence, so the tail is carried across segments.
let pendingRaw = "";
// One span per word in `pendingRaw`, with holes for untimed words. A parallel array keeps
// existing word-index cuts stable; repairs within a sentence do not move its outer span.
let pendingSpans: Array<TimedWord | undefined> = [];
let loggedTimingGap = false;
let pendingBoundaryTimer: ReturnType<typeof setTimeout> | undefined;
let pendingBoundaryRequest: { requestId: number; sessionId: number; seq: number } | undefined;
// The active capture run. CLEAR_CONTEXT (Stop/Start) advances it; an in-flight
// punctuate() from an older run must not write back into the new run's buffer.
let activeSessionId = 0;

self.addEventListener("message", (event: MessageEvent<SegmenterCommand>) => {
  const message = event.data;

  if (message.type === "CLEAR_CONTEXT") {
    clearPendingBoundary();
    activeSessionId = message.sessionId;
    pendingRaw = "";
    pendingSpans = [];
    textRepairDiagnostics = emptyTextRepairDiagnostics();
    return;
  }

  if (message.type === "INIT") {
    // Start the wordlist fetch now so the first lines are already repairable.
    // Failure is non-fatal: without it, text passes through unrepaired.
    void ensureWordlist();
    return;
  }

  if (message.type === "REPAIR_LINE_BOUNDARIES") {
    // The wordlist may still be loading on a very short capture; without it the pass has
    // no evidence and correctly changes nothing.
    void ensureWordlist().then(() => {
      const vocab = wordlist;
      const { joins, examined } = vocab
        ? repairLineBoundaries(message.lines, (first, second) => {
            const join = joinCandidate(first, second, vocab);
            if (join) {
              recordAppliedJoin(join);
            }
            return join;
          })
        : { joins: [], examined: 0 };
      post({
        type: "LINE_BOUNDARIES_REPAIRED",
        requestId: message.requestId,
        sessionId: message.sessionId,
        joins,
        examined
      });
    });
    return;
  }

  if (message.type === "SEGMENT_TEXT") {
    punctuate(message.text, message.requestId, message.sessionId, message.seq, message.final, message.drain === true, message.words).catch((error) => {
      post({
        type: "SEGMENTER_ERROR",
        requestId: message.requestId,
        sessionId: message.sessionId,
        seq: message.seq,
        error: error instanceof Error ? error.message : String(error)
      });
    });
  }

  if (message.type === "FLUSH") {
    // Stop drain: drop any held-boundary hold (its text stays in pendingRaw) and
    // force-emit everything remaining under this request, so nothing is lost.
    clearPendingBoundary();
    punctuate("", message.requestId, message.sessionId, message.seq, true, true).catch((error) => {
      post({
        type: "SEGMENTER_ERROR",
        requestId: message.requestId,
        sessionId: message.sessionId,
        seq: message.seq,
        error: error instanceof Error ? error.message : String(error)
      });
    });
  }
});

// The newest word in the held buffer that carries a measured time. Untimed words are holes
// in `pendingSpans`, so the last entry is not necessarily the last timing.
function lastTimedSpan(spans: Array<TimedWord | undefined>): TimedWord | undefined {
  for (let index = spans.length - 1; index >= 0; index -= 1) {
    const span = spans[index];
    if (span) {
      return span;
    }
  }
  return undefined;
}

async function punctuate(
  sourceText: string,
  requestId: number,
  sessionId: number,
  seq: number,
  final: boolean,
  forceFlush: boolean,
  words?: TimedWord[]
) {
  // The ASR already emits cased, punctuated text - pass it through untouched and
  // only segment it below.
  const casedText = cleanAsrText(sourceText);
  // Word index at which the silence before this batch forces a cut, or undefined. Measured
  // before the append, because afterwards the two sides are one buffer and the gap between
  // them is gone. See LONG_PAUSE_CUT_MS.
  let forcedBoundary: number | undefined;
  if (casedText.length >= MIN_TEXT_LENGTH) {
    const heldWords = pendingRaw ? pendingRaw.split(/\s+/).filter(Boolean).length : 0;
    const heldTail = lastTimedSpan(pendingSpans);
    const incomingHead = words?.[0];
    if (heldWords > 0 && heldTail && incomingHead && incomingHead.startMs - heldTail.endMs >= LONG_PAUSE_CUT_MS) {
      forcedBoundary = heldWords;
    }
    clearPendingBoundary();
    pendingRaw = pendingRaw ? `${pendingRaw} ${casedText}` : casedText;
    // Preserve one-to-one indexing. Pad mismatches with holes rather than shifting
    // plausible-looking timings onto the wrong words.
    const incoming = casedText.split(/\s+/).filter(Boolean).length;
    const timed = words && words.length === incoming ? words : undefined;
    if (!timed && !loggedTimingGap) {
      loggedTimingGap = true;
      console.warn(
        `[TranskribEST][seg] no word timing - ${
          words ? `${words.length} words for ${incoming} text words` : "the ASR segment carried none"
        }`
      );
    }
    for (let i = 0; i < incoming; i += 1) {
      pendingSpans.push(timed?.[i]);
    }
  }

  if (pendingRaw.length < MIN_TEXT_LENGTH) {
    post({ type: "SEGMENTED_RESULT", requestId, sessionId, seq, texts: [] });
    return;
  }

  const punctuated = pendingRaw;
  const rawWords = pendingRaw.split(/\s+/).filter(Boolean);
  const punctWords = rawWords;

  // A short punctuated sentence is complete when more text follows; only the tail may be
  // a truncation continued by the next segment. Same-speaker fragments can be rejoined later.
  const committed: Array<{ start: number; end: number }> = [];
  let start = 0;
  for (let i = 0; i < punctWords.length; i += 1) {
    const isTail = i === punctWords.length - 1;
    // The silence cuts here whatever the punctuation did or did not do; MIN_SENTENCE_WORDS
    // does not apply, because a one-word turn before a long pause is a whole turn.
    const forcedHere = forcedBoundary !== undefined && i === forcedBoundary - 1;
    if (forcedHere || (/[.!?]$/.test(punctWords[i]) && (!isTail || i - start + 1 >= MIN_SENTENCE_WORDS))) {
      committed.push({ start, end: i });
      start = i + 1;
    }
  }
  let tailStart = start;
  // A tail commit may be reconsidered, but never across a silence-confirmed forced cut.
  const popBackLimit = forcedBoundary ?? 0;
  const mayPopBack = () => committed.length > 0 && committed[committed.length - 1].start >= popBackLimit;

  // Acoustic + lexical fusion: an endpoint only cuts if the ASR's own punctuation
  // agrees the buffer ends on a sentence end. A pause it reads as mid-sentence (a
  // hesitation) is held back like a soft flush.
  const punctuationEndsHere = punctWords.length > 0 && /[.!?]$/.test(punctWords[punctWords.length - 1]);
  // If the text carries no marks at all, trust the acoustic endpoint and flush, or
  // short utterances would never appear.
  const punctuationApplied = /[.,!?;:]/.test(punctuated);

  if (forceFlush) {
    // Stop drain: commit every remaining word (even a clause with no sentence-end
    // period), holding nothing back, so the buffer is emptied losslessly.
    if (tailStart < punctWords.length) {
      committed.push({ start: tailStart, end: punctWords.length - 1 });
    }
    tailStart = punctWords.length;
  } else if (final && (punctuationEndsHere || !punctuationApplied)) {
    if (tailStart < punctWords.length) {
      committed.push({ start: tailStart, end: punctWords.length - 1 });
    }
    tailStart = punctWords.length;
    if (mayPopBack()) {
      const held = committed.pop()!;
      tailStart = held.start;
      schedulePendingBoundary(requestId, sessionId, seq);
    }
  } else {
    // Hold back the buffer's last sentence: a period on the final word is often a
    // truncation artifact. Keep it pending until the next words confirm it.
    if (tailStart === punctWords.length && mayPopBack()) {
      tailStart = committed.pop()!.start;
    }
    // An acoustic endpoint whose text does not end a sentence still holds its tail here,
    // and if the recording ends on it nothing else arrives to release it - it sat in the
    // buffer until Stop. The same timer the branch above uses lets it out.
    if (final && tailStart < punctWords.length) {
      schedulePendingBoundary(requestId, sessionId, seq);
    }
    // Safety valve: flush up to the last comma/clause boundary, not a hard word
    // cap that would orphan the straddling word. Respect MIN_SENTENCE_WORDS so a
    // short leading marker ("Now,") isn't orphaned either.
    if (punctWords.length - tailStart >= MAX_BUFFER_WORDS) {
      let cut = -1;
      for (let i = punctWords.length - 2; i >= tailStart; i -= 1) {
        if (/[,;:.!?]$/.test(punctWords[i]) && i - tailStart + 1 >= MIN_SENTENCE_WORDS) {
          cut = i;
          break;
        }
      }
      if (cut < tailStart) {
        cut = punctWords.length - 1 - FORCE_FLUSH_TAIL_WORDS;
      }
      if (cut >= tailStart) {
        committed.push({ start: tailStart, end: cut });
        tailStart = cut + 1;
      }
    }
  }

  pendingRaw = rawWords.slice(tailStart).join(" ");
  // Guard against the two arrays ever drifting apart: they are indexed together, and a
  // silent mismatch would date lines rather than fail. Drop the timing instead.
  if (pendingSpans.length !== rawWords.length) {
    pendingSpans = new Array<TimedWord | undefined>(rawWords.length).fill(undefined);
  }
  const committedSpans = committed.map(({ start: s, end }) => spanFor(pendingSpans, s, end));
  pendingSpans = pendingSpans.slice(tailStart);

  if (committed.length === 0) {
    post({ type: "SEGMENTED_RESULT", requestId, sessionId, seq, texts: [], pending: Boolean(pendingBoundaryRequest) });
    return;
  }

  const sentences = committed.map(({ start: s, end }) => punctWords.slice(s, end + 1).join(" "));
  // Repair ASR-split words last, on the text that is actually about to be shown.
  await ensureWordlist();
  if (sessionId !== activeSessionId) {
    return;
  }
  // Per sentence, not over the joined text: a split word cannot straddle a sentence
  // boundary anyway, since the head would end in punctuation.
  // Keep each sentence's span with its text through the filter, or a dropped empty
  // sentence would shift every span after it onto the wrong line.
  const kept = sentences
    .map((sentence, index) => ({ text: rejoinSplitWords(cleanAsrText(sentence)), span: committedSpans[index] }))
    .filter((entry) => Boolean(entry.text));
  const texts = kept.map((entry) => entry.text);
  // Per line, not per batch. `spanFor` already answers for one line at a time, and one
  // line whose edge word came untimed is no reason to date the rest of the batch by word
  // count. Sent only when at least one line has a span, so "no timing at all" stays
  // distinguishable from "timing with holes".
  const perLine = kept.map((entry) => entry.span ?? null);
  const spans = perLine.some(Boolean) ? perLine : undefined;
  post({
    type: "SEGMENTED_RESULT",
    requestId,
    sessionId,
    seq,
    texts,
    spans,
    pending: Boolean(pendingBoundaryRequest),
    diagnostics: textRepairDiagnostics
  });
}

// A sentence's extent is its first word's start and its last word's end. Undefined if
// either edge arrived untimed - a half-known interval is not an interval.
function spanFor(
  spans: Array<TimedWord | undefined>,
  start: number,
  end: number
): { startMs: number; endMs: number } | undefined {
  const first = spans[start];
  const last = spans[end];
  if (!first || !last) {
    return undefined;
  }
  return { startMs: first.startMs, endMs: Math.max(last.endMs, first.startMs) };
}

function schedulePendingBoundary(requestId: number, sessionId: number, seq: number) {
  clearPendingBoundary();
  pendingBoundaryRequest = { requestId, sessionId, seq };
  pendingBoundaryTimer = setTimeout(() => {
    const request = pendingBoundaryRequest;
    pendingBoundaryTimer = undefined;
    pendingBoundaryRequest = undefined;
    if (!request || request.sessionId !== activeSessionId) {
      return;
    }
    punctuate("", request.requestId, request.sessionId, request.seq, true, true).catch((error) => {
      post({
        type: "SEGMENTER_ERROR",
        requestId: request.requestId,
        sessionId: request.sessionId,
        seq: request.seq,
        error: error instanceof Error ? error.message : String(error)
      });
    });
  }, LAST_SENTENCE_HOLD_MS);
}

function clearPendingBoundary() {
  const request = pendingBoundaryRequest;
  if (pendingBoundaryTimer !== undefined) {
    clearTimeout(pendingBoundaryTimer);
    pendingBoundaryTimer = undefined;
  }
  pendingBoundaryRequest = undefined;
  if (request) {
    post({ type: "SEGMENTER_PENDING_CLEARED", requestId: request.requestId, sessionId: request.sessionId });
  }
}

function ensureWordlist(): Promise<void> {
  if (!wordlistPromise) {
    wordlistPromise = (async () => {
      try {
        const response = await fetch(WORDLIST_URL);
        if (!response.ok) {
          throw new Error(`wordlist not found (${response.status})`);
        }
        const text = await response.text();
        const counts = new Map<string, number>();
        let total = 0;
        for (const line of text.split("\n")) {
          const trimmed = line.trim();
          if (!trimmed) {
            continue;
          }
          const [word, rawCount] = trimmed.split(/\s+/, 2);
          const count = rawCount === undefined ? 1 : Number.parseInt(rawCount, 10);
          const safeCount = Number.isFinite(count) && count > 0 ? count : 1;
          counts.set(word, safeCount);
          total += safeCount;
        }
        wordlist = { counts, total: Math.max(1, total) };
        console.info(`[TranskribEST] wordlist loaded (${counts.size} words)`);
      } catch (error) {
        console.warn("[TranskribEST] no wordlist, split words left unrepaired", error);
      }
    })();
  }
  return wordlistPromise;
}

// Weld back words the ASR split in two. Conservative by construction - every
// condition below exists to avoid changing text that was already correct.
function rejoinSplitWords(text: string): string {
  const vocab = wordlist;
  if (!vocab) {
    return text;
  }
  const words = text.split(/\s+/).filter(Boolean);
  textRepairDiagnostics.sentences += 1;
  textRepairDiagnostics.tokens += words.length;
  const best: Array<{ score: number; out: string[]; joins: JoinCandidate[] }> = [{ score: 0, out: [], joins: [] }];

  for (let i = 0; i < words.length; i += 1) {
    const current = best[i];
    if (!current) {
      continue;
    }

    const kept = {
      score: current.score + wordScore(vocab, normalizedWord(words[i])),
      out: [...current.out, words[i]],
      joins: current.joins
    };
    if (!best[i + 1] || kept.score > best[i + 1].score) {
      best[i + 1] = kept;
    }

    const join = joinCandidate(words[i], words[i + 1], vocab);
    if (join) {
      const joined = {
        score: current.score + join.score,
        out: [...current.out, join.token],
        joins: [...current.joins, join]
      };
      if (!best[i + 2] || joined.score > best[i + 2].score) {
        best[i + 2] = joined;
      }
    }
  }

  const selected = best[words.length];
  if (!selected) {
    return words.join(" ");
  }
  for (const join of selected.joins) {
    recordAppliedJoin(join);
  }
  return selected.out.join(" ");
}

function joinCandidate(first: string, second: string | undefined, vocab: WordStats): JoinCandidate | undefined {
  textRepairDiagnostics.joinAttempts += 1;
  if (second === undefined) {
    textRepairDiagnostics.rejected.missingSecond += 1;
    return undefined;
  }
  if (PUNCT_END_RE.test(first)) {
    textRepairDiagnostics.rejected.boundary += 1;
    return undefined;
  }
  // Genuine splits always left the tail lowercase; a capitalised one is a name or
  // an abbreviation ("Ott Karu", "LH V").
  if (second[0] !== second[0].toLowerCase() || second[0] === second[0].toUpperCase()) {
    textRepairDiagnostics.rejected.capitalizedTail += 1;
    return undefined;
  }

  const a = normalizedWord(first);
  const b = normalizedWord(second);
  const merged = a + b;
  const mergedCount = wordCount(vocab, merged);
  if (!a || !b) {
    textRepairDiagnostics.rejected.missingParts += 1;
    return undefined;
  }
  if (mergedCount <= 0) {
    textRepairDiagnostics.rejected.missingJoined += 1;
    return undefined;
  }

  const aCount = wordCount(vocab, a);
  const bCount = wordCount(vocab, b);
  const brokenHead = aCount <= 0 && a.length >= MIN_BROKEN_HEAD;
  // An inflectional ending counts as "not a word" here however often the corpus
  // used it as one; see INFLECTIONAL_TAILS. Only this test is affected - the
  // frequency branch below still compares real counts.
  const tailIsWord = bCount > 0 && !INFLECTIONAL_TAILS.has(b);
  const strandedTail = !tailIsWord && b.length <= MAX_STRANDED_TAIL;
  // A missing head is not evidence for joining: anchoring it through
  // nonZeroCount(0) would let frequent merged words beat any real tail ("s on" ->
  // "son"). If the head is absent, compare against the tail frequency instead.
  const joinAnchor = aCount > 0 && bCount > 0 ? Math.min(aCount, bCount) : aCount <= 0 ? bCount : nonZeroCount(bCount);
  const joinRatio = aCount > 0 && bCount > 0 ? STRONG_JOIN_RATIO : SHORT_HEAD_JOIN_RATIO;
  const strongJoined =
    mergedCount >= STRONG_JOIN_MIN_COUNT && mergedCount >= joinAnchor * joinRatio;

  if (!brokenHead && !strandedTail && !strongJoined) {
    textRepairDiagnostics.rejected.weakEvidence += 1;
    return undefined;
  }

  const tailPunct = TAIL_PUNCT_RE.exec(second)?.[0] ?? "";
  const joinedToken = first + second.slice(0, second.length - tailPunct.length) + tailPunct;
  const reason: TextRepairJoinExample["reason"] = brokenHead ? "brokenHead" : strandedTail ? "strandedTail" : "strongJoined";
  return {
    token: joinedToken,
    first,
    second,
    joined: joinedToken,
    reason,
    firstCount: aCount,
    secondCount: bCount,
    joinedCount: mergedCount,
    // A joined candidate is one lexical item. Comparing log probabilities gives it
    // the usual language-model advantage over two unlikely adjacent pieces, while
    // the candidate gate above keeps ordinary two-word phrases out of the race.
    score: wordScore(vocab, merged)
  };
}

function normalizedWord(word: string): string {
  return word.replace(STRIP_RE, "").toLowerCase();
}

function wordCount(vocab: WordStats, word: string): number {
  return vocab.counts.get(word) ?? 0;
}

function nonZeroCount(count: number): number {
  return count > 0 ? count : 1;
}

function emptyTextRepairDiagnostics(): TextRepairDiagnostics {
  return {
    sentences: 0,
    tokens: 0,
    joinAttempts: 0,
    joinsApplied: 0,
    rejected: {
      missingSecond: 0,
      boundary: 0,
      capitalizedTail: 0,
      missingParts: 0,
      missingJoined: 0,
      weakEvidence: 0
    },
    applied: {
      brokenHead: 0,
      strandedTail: 0,
      strongJoined: 0
    },
    examples: []
  };
}

function recordAppliedJoin(join: JoinCandidate) {
  textRepairDiagnostics.joinsApplied += 1;
  textRepairDiagnostics.applied[join.reason] += 1;
  if (textRepairDiagnostics.examples.length >= TEXT_REPAIR_EXAMPLE_LIMIT) {
    return;
  }
  const { first, second, joined, reason, firstCount, secondCount, joinedCount } = join;
  textRepairDiagnostics.examples.push({ first, second, joined, reason, firstCount, secondCount, joinedCount });
}

function wordScore(vocab: WordStats, word: string): number {
  const vocabSize = Math.max(1, vocab.counts.size);
  const count = nonZeroCount(wordCount(vocab, word));
  return Math.log(count / (vocab.total + vocabSize));
}

function post(message: SegmenterEvent) {
  self.postMessage(message);
}
