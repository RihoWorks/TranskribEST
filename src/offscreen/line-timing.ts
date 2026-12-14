export type LineWordSpan = { startMs: number; endMs: number };

export type TimedLinePlacement = {
  text: string;
  atMs: number;
  timingSource: "word" | "estimated";
  span: {
    start: number;
    end: number;
    audioStartMs?: number;
    audioEndMs?: number;
  };
};

export type LineTimingBatch = {
  lines: TimedLinePlacement[];
  lastEmittedAtMs: number;
  lastMeasuredEndMs?: number;
};

// Lay segmenter output onto the capture clock. Per-line word spans win where present;
// holes remain estimated so one untimed line cannot discard its neighbours' real times.
export function placeSegmentedLines(
  texts: string[],
  spans: Array<LineWordSpan | null> | undefined,
  batchEndMs: number,
  previousLineEndMs: number
): LineTimingBatch {
  const validSpans = spans?.length === texts.length ? spans : undefined;
  const lastMeasuredEndMs = validSpans?.reduce<number | undefined>(
    (latest, span) => span?.endMs ?? latest,
    undefined
  );
  if (texts.length === 0) {
    return { lines: [], lastEmittedAtMs: batchEndMs, lastMeasuredEndMs };
  }

  const spanStart = Math.min(previousLineEndMs, batchEndMs);
  const spanMs = Math.max(0, batchEndMs - spanStart);
  const weights = texts.map((text) => Math.max(1, wordCount(text)));
  const totalWeight = weights.reduce((sum, weight) => sum + weight, 0);
  let consumed = 0;
  let lastEmittedAtMs = batchEndMs;
  const lines = texts.map((text, index): TimedLinePlacement => {
    const start = consumed / totalWeight;
    consumed += weights[index];
    const end = index === texts.length - 1 ? 1 : consumed / totalWeight;
    const estimatedAtMs = index === texts.length - 1 ? batchEndMs : spanStart + spanMs * end;
    const measured = validSpans?.[index] ?? undefined;
    lastEmittedAtMs = measured?.endMs ?? estimatedAtMs;
    return {
      text,
      atMs: lastEmittedAtMs,
      timingSource: measured ? "word" : "estimated",
      span: {
        start,
        end,
        audioStartMs: measured?.startMs,
        audioEndMs: measured?.endMs
      }
    };
  });

  return { lines, lastEmittedAtMs, lastMeasuredEndMs };
}

function wordCount(text: string): number {
  return text.trim().split(/\s+/).filter(Boolean).length;
}
