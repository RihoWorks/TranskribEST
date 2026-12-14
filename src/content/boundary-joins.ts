import type { LineMark } from "../types/messages/overlay";
import type { LineBoundaryJoin } from "../types/messages/segmenter";

/** Any row with text and the seq it was last given. The panel's TranscriptLine qualifies. */
export type JoinableRow = { seq?: number; text: string; mark?: LineMark };
export type BoundaryRepairDiagnostics = { examined: number; joined: number; examples?: string[] };
export type BoundaryRepairResult<T extends JoinableRow> = {
  lines: T[];
  diagnostics: BoundaryRepairDiagnostics;
  changed: boolean;
};

/**
 * Place each Stop-time join on whichever rows now hold its two halves.
 *
 * A panel row is not always one of the segmenter's lines. `appendFinal` merges consecutive
 * lines from the same speaker into the previous row and keeps only the LATER seq, so one
 * row can cover several lines and an earlier seq can be absent from the panel entirely.
 *
 * That is why a join travels as two words and their merged form rather than as replacement
 * line text. Keyed on seq, replacement text would find the second half's row, fail to find
 * the first, and overwrite a merged row holding both with the fragment belonging to one -
 * destroying real text rather than joining two words.
 *
 * Applied whole or refused whole. Half a join is worse than none: the second row would
 * lose its first word with nowhere for it to land.
 *
 * Returns how many were applied. Rows emptied by a join are left empty for the caller to
 * drop, because only the caller knows what else hangs off a row.
 */
export function applyLineBoundaryJoins(rows: JoinableRow[], joins: LineBoundaryJoin[]): LineBoundaryJoin[] {
  const applied: LineBoundaryJoin[] = [];
  for (const join of joins) {
    const firstIndex = rows.findIndex((row) => row.seq === join.firstSeq);
    const secondIndex = rows.findIndex((row) => row.seq === join.secondSeq);
    if (secondIndex < 0) {
      continue;
    }

    if (firstIndex < 0 || firstIndex === secondIndex) {
      // The first half's row was merged into this one and its seq went with it, so both
      // words already sit here with a space between them. Nothing moves between rows.
      const row = rows[secondIndex];
      const needle = `${join.first} ${join.second}`;
      const at = row.text.indexOf(needle);
      if (at < 0) {
        continue;
      }
      // A rendered row may cover several source lines. If the pair occurs twice, its
      // original boundary is ambiguous; preserve a visible split rather than corrupt text.
      if (row.text.indexOf(needle, at + 1) >= 0) {
        continue;
      }
      row.text = `${row.text.slice(0, at)}${join.joined}${row.text.slice(at + needle.length)}`;
      applied.push(join);
      continue;
    }

    const first = rows[firstIndex];
    const second = rows[secondIndex];
    const head = first.text.trimEnd();
    const tail = second.text.trimStart();
    // Refuse unless both rows still end and begin with what the pass saw. Anything else
    // means the rows moved under us.
    if (!head.endsWith(join.first) || !tail.startsWith(join.second)) {
      continue;
    }
    first.text = `${head.slice(0, head.length - join.first.length)}${join.joined}`;
    second.text = tail.slice(join.second.length).trimStart();
    applied.push(join);
  }
  return applied;
}

export function applyBoundaryRepairs<T extends JoinableRow>(
  rows: T[],
  joins: LineBoundaryJoin[],
  examined: number
): BoundaryRepairResult<T> {
  const next = rows.map((row) => ({ ...row }));
  const applied = applyLineBoundaryJoins(next, joins);
  const diagnostics: BoundaryRepairDiagnostics = {
    examined,
    joined: applied.length,
    ...(applied.length > 0 ? { examples: applied.slice(0, 12).map((join) => join.joined) } : {})
  };
  if (applied.length === 0) {
    return { lines: rows, diagnostics, changed: false };
  }

  const lines: T[] = [];
  for (const line of next) {
    if (line.text.trim().length > 0) {
      lines.push(line);
    } else if (line.mark) {
      // Its only word went to the row before, so the mark follows it there.
      const previous = lines.at(-1);
      if (previous) {
        previous.mark = mergeMarks(previous.mark, line.mark);
      }
    }
  }
  return { lines, diagnostics, changed: true };
}

function mergeMarks(kept: LineMark | undefined, moved: LineMark): LineMark {
  const notes = [kept?.note, moved.note].filter((note): note is string => Boolean(note));
  return notes.length > 0 ? { note: notes.join(" / ") } : {};
}
