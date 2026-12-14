// Which speaker each transcript line belongs to: diarization turns on a timeline against
// lines with their own measured bounds, matched by overlap.
//
// Pure - turns and line timings in, assignments out - and outside CapturePipeline so it
// can be tested without a browser.

import type { SpeakerAssignment, TimingSource } from "../types/messages/common";

export type SpeakerTurn = { startMs: number; endMs: number; speakerId: string; speakerLabel: string };

export type LineTiming = {
  seq: number;
  atMs: number;
  startMs?: number;
  // Where the line's speech ended. Equal to `atMs` unless the line carried measured
  // bounds - and a boundary split is the case where those two differ and it matters.
  endMs: number;
  text: string;
  timingSource?: TimingSource;
};

// One line's decision, handed back for the caller to log. Logging needs a console and a
// dedup set; the decision needs neither.
export type MappingDecision = {
  line: LineTiming;
  spanStart: number;
  spanEnd: number;
  overlapById: Map<string, { ms: number; label: string }>;
  best?: { id: string; ms: number; label: string };
  confidence: number;
  turns: SpeakerTurn[];
  reason: string;
};

export type TurnMapping = {
  assignments: SpeakerAssignment[];
  // How many lines had more than one candidate speaker, and what share of the overlap the
  // winner took on average. Reported rather than logged here: it says how often the
  // majority-overlap rule had to choose inside one row, which is worth watching.
  contested: number;
  winnerShare: number;
};

function overlapByTurn(turns: SpeakerTurn[], spanStart: number, spanEnd: number) {
  const overlapById = new Map<string, { ms: number; label: string }>();
  for (const turn of turns) {
    const overlap = Math.min(spanEnd, turn.endMs) - Math.max(spanStart, turn.startMs);
    if (overlap > 0) {
      const current = overlapById.get(turn.speakerId) ?? { ms: 0, label: turn.speakerLabel };
      current.ms += overlap;
      overlapById.set(turn.speakerId, current);
    }
  }
  return overlapById;
}

export function mapTurnsToLines(
turns: SpeakerTurn[],
lineTimes: LineTiming[],
options: { minLineAtMs?: number; onDecision?: (decision: MappingDecision) => void } = {}
): TurnMapping {
const { minLineAtMs = 0, onDecision } = options;
  if (turns.length === 0 || lineTimes.length === 0) {
  return { assignments: [], contested: 0, winnerShare: 0 };
}
  const assignments: SpeakerAssignment[] = [];
  let previousAtMs = 0;
  let previousSpeakerId: string | undefined;
  let contested = 0;
  let winnerShare = 0;
  // Fallback intervals depend on chronological order; emission order may differ.
  const ordered = [...lineTimes].sort((a, b) => (a.startMs ?? a.atMs) - (b.startMs ?? b.atMs));
  for (const line of ordered) {
    if (line.timingSource !== "word") {
      continue;
    }
    const spanEnd = line.endMs;
    const tightStart = line.startMs !== undefined ? Math.min(line.startMs, spanEnd) : undefined;
    const reachStart = previousAtMs;
    previousAtMs = spanEnd;
    // Lock by spoken end, the same field used for overlap. Boundary halves can share arrival time.
    if (line.endMs < minLineAtMs) {
      continue;
    }
    // Prefer the line's measured interval. If it overlaps no turn, extend back to the
    // previous line so a gap does not force retention of the noisier live label.
    let overlapById = overlapByTurn(turns, tightStart ?? reachStart, spanEnd);
    if (overlapById.size === 0 && tightStart !== undefined) {
      overlapById = overlapByTurn(turns, reachStart, spanEnd);
    }
    const spanStart = tightStart ?? reachStart;
    let best: { id: string; ms: number; label: string } | undefined;
    let totalOverlapMs = 0;
    for (const [id, value] of overlapById) {
      totalOverlapMs += value.ms;
      if (!best || value.ms > best.ms) {
        best = { id, ms: value.ms, label: value.label };
      }
    }
    // Avoid a "no opinion" result: assign the nearest turn when overlap fails and let
    // confidence express the weak match instead of retaining a noisier live label.
    if (!best) {
      const middle = (spanStart + spanEnd) / 2;
      let nearest: { turn: SpeakerTurn; distance: number } | undefined;
      for (const turn of turns) {
        const distance = middle < turn.startMs ? turn.startMs - middle : middle > turn.endMs ? middle - turn.endMs : 0;
        if (!nearest || distance < nearest.distance) {
          nearest = { turn, distance };
        }
      }
      if (nearest) {
        best = { id: nearest.turn.speakerId, ms: 0, label: nearest.turn.speakerLabel };
      }
    }
    // A line can straddle a speaker change, so more than one diarization turn may
    // overlap it. Counting contested lines says how often the majority-overlap
    // rule had to choose between speakers inside one transcript row.
    const isContested = overlapById.size > 1;
    if (overlapById.size > 1) {
      contested += 1;
      winnerShare += best ? best.ms / Math.max(1, totalOverlapMs) : 0;
    }
    if (best) {
      const confidence = Math.max(0, Math.min(0.99, best.ms / Math.max(1, spanEnd - spanStart)));
      const isSwitch = previousSpeakerId !== undefined && previousSpeakerId !== best.id;
      if (onDecision && (isContested || isSwitch || confidence < 0.8)) {
        onDecision({
          line,
          spanStart,
          spanEnd,
          overlapById,
          best,
          confidence,
          turns,
          reason: [isSwitch ? "switch" : "", isContested ? "contested" : "", confidence < 0.8 ? "low-confidence" : ""]
            .filter(Boolean)
            .join("+")
        });
      }
      assignments.push({ seq: line.seq, speakerId: best.id, speakerLabel: best.label, speakerConfidence: confidence });
      previousSpeakerId = best.id;
    }
  }
return { assignments, contested, winnerShare };
}
