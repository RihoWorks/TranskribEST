import type { LineSpan, SpeakerInfo } from "../types/messages/common";

export type RoutedSpeakerLine = {
  text: string;
  speaker: SpeakerInfo;
  span?: LineSpan;
};

export function routeSpeakerBoundary(
  text: string,
  speaker: SpeakerInfo,
  previousSpeaker: SpeakerInfo | undefined,
  span: LineSpan | undefined,
  minTailWords: number
): RoutedSpeakerLine[] {
  if (!previousSpeaker) {
    return [{ text, speaker, span }];
  }

  const split = splitBoundaryText(text);
  if (!split) {
    return [{ text, speaker, span }];
  }

  // A very short tail is usually the previous speaker's phrase split by a pause, not a
  // new turn. Keeping the whole line together avoids manufacturing a one-word speaker.
  if (wordCount(split.nextText) < minTailWords) {
    return [{ text, speaker: previousSpeaker, span }];
  }

  const previousWords = Math.max(1, wordCount(split.previousText));
  const nextWords = Math.max(1, wordCount(split.nextText));
  const share = previousWords / (previousWords + nextWords);
  const middle = span ? span.start + (span.end - span.start) * share : undefined;
  const audioMiddle =
    span?.audioStartMs !== undefined && span.audioEndMs !== undefined
      ? span.audioStartMs + (span.audioEndMs - span.audioStartMs) * share
      : undefined;

  return [
    {
      text: split.previousText,
      speaker: previousSpeaker,
      span: span && {
        start: span.start,
        end: middle!,
        audioStartMs: span.audioStartMs,
        audioEndMs: audioMiddle
      }
    },
    {
      text: split.nextText,
      speaker,
      span: span && {
        start: middle!,
        end: span.end,
        audioStartMs: audioMiddle,
        audioEndMs: span.audioEndMs
      }
    }
  ];
}

export function wordCount(text: string): number {
  const trimmed = text.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

function splitBoundaryText(text: string): { previousText: string; nextText: string } | undefined {
  const chunks = text.match(/[^.!?]+[.!?]+|[^.!?]+$/g)?.map((chunk) => chunk.trim()).filter(Boolean) ?? [];
  if (chunks.length < 2) {
    return undefined;
  }

  const previousText = chunks.slice(0, -1).join(" ").trim();
  const nextText = chunks.at(-1)?.trim() ?? "";
  return previousText && nextText ? { previousText, nextText } : undefined;
}
