// Which transcript lines open a paragraph, when one speaker's consecutive sentences are
// read as a block. Display and TXT export only: a line stays the unit of timing, speaker,
// editing and everything else.
export type ParagraphLine = {
  atMs?: number;
  speakerId?: string;
  marker?: string;
  text?: string;
};

// A paragraph runs until the speaker changes. Once it is PARAGRAPH_SOFT_MS long it ends
// after the next line that finishes a sentence, and at PARAGRAPH_HARD_MS it ends at the
// next line whatever the text does, so a lecture with one speaker does not become one
// wall of text.
//
// No pause is required on top of the sentence end: a line boundary already is one, since
// the recognizer ends a line on silence, and a longer pause rarely falls on a sentence
// end. The measurement is in docs/ARCHITECTURE.md.
export const PARAGRAPH_SOFT_MS = 45_000;
export const PARAGRAPH_HARD_MS = 120_000;

// Sentence-final punctuation, allowing a closing quote or bracket after it.
const SENTENCE_END = /[.!?…]["'”»)\]]*\s*$/;

function endsSentence(line: ParagraphLine): boolean {
  // A line without text cannot say, so the length alone decides.
  return line.text === undefined || SENTENCE_END.test(line.text);
}

export function paragraphStarts(lines: readonly ParagraphLine[]): boolean[] {
  const starts: boolean[] = [];
  let openedAt: number | undefined;
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const previous = index > 0 ? lines[index - 1] : undefined;
    // A marker is a new source whose clock restarts at zero, so nothing before it can be
    // measured against anything after.
    let start = !previous || Boolean(line.marker) || line.speakerId !== previous.speakerId;
    if (!start && previous && openedAt !== undefined && line.atMs !== undefined) {
      const length = line.atMs - openedAt;
      start = length >= PARAGRAPH_HARD_MS || (length >= PARAGRAPH_SOFT_MS && endsSentence(previous));
    }
    if (start || openedAt === undefined) {
      openedAt = line.atMs;
    }
    starts.push(start);
  }
  return starts;
}
