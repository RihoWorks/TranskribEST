import type { BoundaryLine, LineBoundaryJoin } from "../../types/messages/segmenter";

// A line ending in punctuation was ended BY that punctuation, so its last word is
// complete. Only a line cut for some other reason - a batch commit - can hold half a
// word. On one measured 23-minute episode that was 39 boundaries out of 301, so the
// gate is doing most of the work before any lexicon is consulted.
const OPEN_LINE_END_RE = /[^.!?,:;)\]"»]$/;

/** What the caller's join gate returns: the merged token, or nothing. */
export type JoinAcross = (first: string, second: string) => { token: string } | undefined;

export type BoundaryRepair = { joins: LineBoundaryJoin[]; examined: number };

/**
 * Join words across line boundaries, which the streaming pass structurally cannot see.
 *
 * In-line repair runs per sentence, so at the last word of every line the successor is
 * undefined and the join is rejected as `missingSecond` - once per line, every line, on
 * every capture ever made. Those are not ordinary positions: a line ends where a batch
 * was committed, and the same cut that ended the line can cut a word in half.
 *
 * `join` is injected rather than imported so this file stays free of the wordlist, and so
 * the boundary rules can be tested without one. It is the SAME gate the in-line pass uses:
 * this adds sight, not permissiveness, and anything the lexicon cannot vouch for stays
 * split.
 *
 * Two refusals belong only here. A tail carrying closing punctuation was finished by it.
 * And two lines with different speakers cannot share a word - though when that happens the
 * interesting thing is not the refusal but that one of the two labels must be wrong.
 */
export function repairLineBoundaries(lines: BoundaryLine[], join: JoinAcross): BoundaryRepair {
  // Worked on a copy indexed by position, because a join rewrites BOTH lines and the
  // second one is then the first half of the next pair.
  const texts = lines.map((line) => line.text);
  const joins: LineBoundaryJoin[] = [];
  let examined = 0;

  for (let i = 0; i < lines.length - 1; i += 1) {
    const first = texts[i].trimEnd();
    const second = texts[i + 1].trimStart();
    if (!first || !second || !OPEN_LINE_END_RE.test(first)) {
      continue;
    }
    // Only when both sides carry a label. An unlabelled line is not evidence of a
    // speaker change, and refusing there would skip the pass on every capture whose
    // diarization produced nothing.
    const here = lines[i].speakerId;
    const next = lines[i + 1].speakerId;
    if (here !== undefined && next !== undefined && here !== next) {
      continue;
    }
    examined += 1;

    const head = first.split(/\s+/);
    const tail = second.split(/\s+/);
    const firstWord = head[head.length - 1];
    const secondWord = tail[0];
    const merged = join(firstWord, secondWord);
    if (!merged) {
      continue;
    }
    head[head.length - 1] = merged.token;
    tail.shift();
    texts[i] = head.join(" ");
    texts[i + 1] = tail.join(" ");
    joins.push({
      firstSeq: lines[i].seq,
      secondSeq: lines[i + 1].seq,
      first: firstWord,
      second: secondWord,
      joined: merged.token
    });
  }

  return { joins, examined };
}
