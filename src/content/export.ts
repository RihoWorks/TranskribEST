import { srtCues } from "./srt";
import type { AsrTimingDiagnostics } from "../types/messages/asr";
import type { SpeakerSource, TimingSource } from "../types/messages/common";
import type { LineMark } from "../types/messages/overlay";
import type { TextRepairDiagnostics } from "../types/messages/segmenter";
import type { DiarizationDiagnostics } from "../types/messages/speaker";
import type { VadSummary } from "../types/messages/vad";

export type ExportLine = {
  ts: string;
  text: string;
  atMs?: number;
  endMs?: number;
  // Said while the media stood still, this long into the standstill; `atMs` is where it stood.
  pausedMs?: number;
  speakerLabel?: string;
  speakerConfidence?: number;
  speakerSource?: SpeakerSource;
  timingSource?: TimingSource;
  marker?: string;
  mark?: LineMark;
};

export type ExportSection = { label: string; lines: ExportLine[] };
export type BoundaryDiagnostics = { examined: number; joined: number; examples?: string[] };

// Validation exports may include pipeline metrics; release exports contain only the transcript.
// Raw embedding dumps reach JSON only when this and EXPORT_DIARIZATION_EMBEDDINGS are enabled.
export const EXPORT_DIAGNOSTICS = false;

export type ExportDiagnostics = {
  asrTiming?: AsrTimingDiagnostics;
  boundary?: BoundaryDiagnostics;
  textRepair?: TextRepairDiagnostics;
  diarization?: DiarizationDiagnostics;
  vadSummary?: VadSummary;
  vadRegions: number;
  voicesLinked: number;
};

// `paragraphStarts`, when given, writes the file the way the panel's paragraph view shows
// it: one block per paragraph under its first line's time and speaker, a blank line between.
export function downloadTranscriptTxt(
  lines: ExportLine[],
  source: string,
  title?: string,
  paragraphStarts?: readonly boolean[]
): void {
  if (lines.length === 0) {
    return;
  }
  const header = `TranskribEST - ${source}\n${new Date().toLocaleString()}\n\n`;
  const body = paragraphStarts ? paragraphTxt(lines, paragraphStarts) : lineTxt(lines);
  triggerDownload(`${header}${body}\n`, "text/plain;charset=utf-8", "txt", title);
}

export function lineTxt(lines: ExportLine[]): string {
  return lines.map((line) => `${markerTxt(line)}${headTxt(line)}${line.text}${markTxt(line)}`).join("\n");
}

// A paragraph's marks go under the whole block, in order: a note placed mid-sentence
// would break the text it is about.
export function paragraphTxt(lines: ExportLine[], starts: readonly boolean[]): string {
  const blocks: Array<{ text: string; marks: string }> = [];
  lines.forEach((line, index) => {
    if (index === 0 || starts[index]) {
      blocks.push({ text: `${markerTxt(line)}${headTxt(line)}${line.text}`, marks: markTxt(line) });
    } else {
      const block = blocks[blocks.length - 1];
      block.text += ` ${line.text}`;
      block.marks += markTxt(line);
    }
  });
  return blocks.map((block) => `${block.text}${block.marks}`).join("\n\n");
}

function markTxt(line: ExportLine): string {
  if (!line.mark) {
    return "";
  }
  return `\n[⚑ ${line.ts}]${line.mark.note ? ` ${line.mark.note}` : ""}`;
}

function markerTxt(line: ExportLine): string {
  return line.marker ? `\n--- ${line.marker} ---\n` : "";
}

function headTxt(line: ExportLine): string {
  return `[${line.ts}] ${line.speakerLabel ? `${line.speakerLabel}: ` : ""}`;
}

export function downloadTranscriptSrt(lines: ExportLine[], title?: string): void {
  const cues = srtCues(lines);
  if (cues.length === 0) {
    return;
  }
  const body = cues
    .map((cue, index) => `${index + 1}\n${srtTime(cue.startMs)} --> ${srtTime(cue.endMs)}\n${cue.text}\n`)
    .join("\n");
  // BOM keeps Estonian characters intact in players that guess legacy encodings.
  triggerDownload(`﻿${body}`, "application/x-subrip;charset=utf-8", "srt", title);
}

export function downloadTranscriptJson(options: {
  lines: ExportLine[];
  sections: ExportSection[];
  exportScope: "all" | number;
  source: string;
  title?: string;
  timeBase: "media" | "elapsed";
  formatElapsed: (ms?: number) => string;
  diagnostics: ExportDiagnostics;
}): void {
  const { lines, sections, exportScope, source, title, timeBase, formatElapsed, diagnostics } = options;
  if (lines.length === 0) {
    return;
  }
  const sectionOf = new Map<ExportLine, number>();
  if (sections.length > 1) {
    sections.forEach((section, index) => {
      for (const line of section.lines) {
        sectionOf.set(line, index);
      }
    });
  }

  const health = EXPORT_DIAGNOSTICS ? buildDiagnostics(diagnostics) : undefined;
  const data = {
    source,
    exportedAt: new Date().toISOString(),
    timeBase,
    ...(sections.length > 1 && exportScope === "all"
      ? {
          sections: sections.map((section, index) => ({
            index,
            label: section.label,
            lines: section.lines.length,
            startMs: section.lines.find((line) => line.atMs !== undefined)?.atMs ?? null
          }))
        }
      : {}),
    ...(sections.length > 1 && exportScope !== "all"
      ? { section: { index: exportScope, label: sections[exportScope]?.label, of: sections.length } }
      : {}),
    lines: lines.map((line) => jsonLine(line, sectionOf.get(line), formatElapsed)),
    ...jsonMarks(lines, sectionOf),
    ...(health && Object.keys(health).length > 0 ? { diagnostics: health } : {})
  };
  triggerDownload(JSON.stringify(data, null, 2), "application/json", "json", title);
}

// One line of the JSON export. `formatEnd` writes the end as the panel would.
export function jsonLine(line: ExportLine, section?: number, formatEnd?: (ms?: number) => string) {
  return {
    start: line.ts,
    ...(section !== undefined ? { section } : {}),
    ...(line.endMs !== undefined && formatEnd ? { end: formatEnd(line.endMs) } : {}),
    ...(line.atMs !== undefined ? { startMs: Math.round(line.atMs) } : {}),
    ...(line.pausedMs !== undefined ? { pausedMs: Math.round(line.pausedMs) } : {}),
    ...(line.endMs !== undefined ? { endMs: Math.round(line.endMs) } : {}),
    ...(line.timingSource ? { timingSource: line.timingSource } : {}),
    speaker: line.speakerLabel,
    ...(line.speakerConfidence !== undefined ? { confidence: Math.round(line.speakerConfidence * 100) / 100 } : {}),
    text: line.text
  };
}

// The user's marks as their own list, so a tool can read them without walking every line.
// `line` indexes `lines` in the same file. Absent when nothing is marked, so an unmarked
// export is unchanged.
export function jsonMarks(lines: ExportLine[], sectionOf: ReadonlyMap<ExportLine, number> = new Map()) {
  const marks = lines.flatMap((line, index) =>
    line.mark
      ? [
          {
            line: index,
            start: line.ts,
            ...(sectionOf.get(line) !== undefined ? { section: sectionOf.get(line) } : {}),
            ...(line.atMs !== undefined ? { startMs: Math.round(line.atMs) } : {}),
            speaker: line.speakerLabel,
            ...(line.mark.note ? { note: line.mark.note } : {})
          }
        ]
      : []
  );
  return marks.length > 0 ? { marks } : {};
}

function buildDiagnostics(diagnostics: ExportDiagnostics) {
  return {
    ...(diagnostics.asrTiming
      ? {
          asr: {
            batches: diagnostics.asrTiming.batches,
            timed: diagnostics.asrTiming.timed,
            rejected: diagnostics.asrTiming.rejected,
            ...(Object.keys(diagnostics.asrTiming.rejectionReasons).length > 0
              ? { rejectionReasons: { ...diagnostics.asrTiming.rejectionReasons } }
              : {}),
            ...(diagnostics.asrTiming.salvaged ? { salvaged: diagnostics.asrTiming.salvaged } : {}),
            ...(diagnostics.asrTiming.feed ? { feed: diagnostics.asrTiming.feed } : {}),
            ...(diagnostics.asrTiming.stages ? { stages: diagnostics.asrTiming.stages } : {})
          }
        }
      : {}),
    ...(diagnostics.boundary ? { lineBoundaries: diagnostics.boundary } : {}),
    ...(diagnostics.textRepair
      ? {
          textRepair: {
            sentences: diagnostics.textRepair.sentences,
            tokens: diagnostics.textRepair.tokens,
            joinAttempts: diagnostics.textRepair.joinAttempts,
            joinsApplied: diagnostics.textRepair.joinsApplied,
            rejected: diagnostics.textRepair.rejected,
            applied: diagnostics.textRepair.applied,
            examples: diagnostics.textRepair.examples
          }
        }
      : {}),
    ...(diagnostics.diarization
      ? {
          speakers: {
            clusters: diagnostics.diarization.clusters,
            segments: diagnostics.diarization.segments,
            method: diagnostics.diarization.path,
            ...(diagnostics.diarization.registryProfilesKnown !== undefined
              ? {
                  voicesKnown: diagnostics.diarization.registryProfilesKnown,
                  voicesCreated: diagnostics.diarization.registryProfilesCreated ?? 0
                }
              : {}),
            voicesLinked: diagnostics.voicesLinked,
            ...(diagnostics.diarization.noise !== undefined
              ? {
                  noise: diagnostics.diarization.noise,
                  minClusterSize: diagnostics.diarization.minClusterSize,
                  minSamples: diagnostics.diarization.minSamples
                }
              : {}),
            ...(diagnostics.diarization.noiseFallbackFrom !== undefined
              ? { noiseFallbackFrom: diagnostics.diarization.noiseFallbackFrom }
              : {}),
            ...(diagnostics.diarization.noiseGateFired !== undefined
              ? { noiseGateFired: diagnostics.diarization.noiseGateFired }
              : {}),
            ...(diagnostics.diarization.blendsDemoted !== undefined
              ? { blendsDemoted: diagnostics.diarization.blendsDemoted }
              : {}),
            ...(diagnostics.diarization.splitsKept !== undefined
              ? { splitsKept: diagnostics.diarization.splitsKept }
              : {}),
            ...(diagnostics.diarization.checkpoints ? { checkpoints: diagnostics.diarization.checkpoints } : {}),
            ...(diagnostics.diarization.identityPass ? { identityPass: diagnostics.diarization.identityPass } : {}),
            ...(diagnostics.diarization.mergeSim !== undefined
              ? { mergeSim: diagnostics.diarization.mergeSim, mergeSimSource: diagnostics.diarization.mergeSimSource }
              : {}),
            ...(diagnostics.diarization.dump ? { dump: diagnostics.diarization.dump } : {})
          }
        }
      : {}),
    ...(diagnostics.vadSummary
      ? { vad: { entries: diagnostics.vadSummary.entries, exits: diagnostics.vadSummary.exits, regions: diagnostics.vadRegions } }
      : {})
  };
}

function srtTime(ms: number): string {
  const total = Math.max(0, Math.round(ms));
  const pad = (value: number, width = 2) => String(value).padStart(width, "0");
  return `${pad(Math.floor(total / 3600000))}:${pad(Math.floor(total / 60000) % 60)}:${pad(Math.floor(total / 1000) % 60)},${pad(total % 1000, 3)}`;
}

function triggerDownload(content: string, mime: string, extension: string, title?: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  const slug = fileTitle(title);
  anchor.download = `transkript-${fileTimestamp()}${slug ? `-${slug}` : ""}.${extension}`;
  (document.body ?? document.documentElement).append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

const FILE_TITLE_MAX = 40;
// Player and site names say nothing about the recording and would use up the length.
const SITE_SUFFIX = /\s*[-|–—•:]\s*(youtube|err( arhiiv)?|jupiter|vikerraadio|raadio 2|klassikaraadio|spotify|vimeo|facebook|twitch|zoom|google meet|microsoft teams)\s*$/i;

// The page title as a file name part: Estonian letters folded to ASCII so the name survives
// e-mail and older tools, cut at a word so the start of the title is what remains.
export function fileTitle(title: string | undefined): string {
  // "(3) " is YouTube's unread-notification count.
  let text = (title ?? "").trim().replace(/^\(\d+\)\s*/, "");
  while (SITE_SUFFIX.test(text)) {
    text = text.replace(SITE_SUFFIX, "");
  }
  const slug = text
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  if (slug.length <= FILE_TITLE_MAX) {
    return slug;
  }
  const cut = slug.slice(0, FILE_TITLE_MAX + 1).lastIndexOf("-");
  return cut > 0 ? slug.slice(0, cut) : slug.slice(0, FILE_TITLE_MAX);
}

function fileTimestamp(): string {
  const now = new Date();
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`;
}
