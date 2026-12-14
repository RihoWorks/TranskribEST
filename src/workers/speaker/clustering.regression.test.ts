import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { hdbscan } from "./hdbscan";
import { buildProfile } from "./profiles";
import { asksWhetherOneVoice, demoteBlendsAndFold } from "./pool-clustering";
import {
  HDBSCAN_KEEP_SPLIT_MAX_SIMILARITY,
  HDBSCAN_KEEP_SPLIT_MIN_SECONDS,
  PROFILE_MIN_COHERENCE,
  HDBSCAN_MIN_CLUSTER_SIZE,
  HDBSCAN_MIN_SAMPLES
} from "./constants";

// End-to-end Stop-time clustering regression over saved embedding pools. Committed fixtures
// cover over-splitting and under-merging; larger local pools are used when available.
// Fixtures intentionally omit transcript text and source URLs.
const LOCAL_POOLS = path.resolve(__dirname, "../../../experiments/paevakaja_30_validation/out/pools");
const LOCAL_REFERENCE = path.resolve(
  __dirname,
  "../../../experiments/paevakaja_30_validation/reference/blind_validation_30_raw_rttm_segments.csv"
);
const FIXTURES = path.resolve(__dirname, "fixtures");
// POOLS=fixtures forces the committed pair even where the full set exists, so the path a
// clone takes can be exercised on a machine that has both.
const haveLocal =
  process.env.POOLS !== "fixtures" && existsSync(LOCAL_POOLS) && existsSync(LOCAL_REFERENCE);
const POOLS = haveLocal ? LOCAL_POOLS : FIXTURES;
const REFERENCE = haveLocal ? LOCAL_REFERENCE : path.join(FIXTURES, "reference.csv");
const BASELINE = path.resolve(__dirname, "clustering.baseline.json");

type Baseline = Record<string, { clusters: number; noise: number; purity: number; unplaced: number }>;

// How far a pool may drift before it counts as a regression. Wide enough that a harmless
// refactor does not fail, narrow enough that the solo-recording failure would have: that
// one went from one speaker to four, and purity with it.
const CLUSTER_TOLERANCE = 2;
const PURITY_TOLERANCE = 0.05;
const NOISE_TOLERANCE = 0.05;

function referenceByShow(): Map<string, Array<{ start: number; end: number; who: string }>> {
  const rows = readFileSync(REFERENCE, "utf8").split(/\r?\n/).filter(Boolean);
  const head = rows[0].replace(/^﻿/, "").split(",");
  const [iShow, iStart, iEnd, iSpk] = ["show_id", "start_seconds", "end_seconds", "speaker_cluster"].map((k) =>
    head.indexOf(k)
  );
  const byShow = new Map<string, Array<{ start: number; end: number; who: string }>>();
  for (const row of rows.slice(1)) {
    const c = row.split(",");
    if (c.length <= iSpk) continue;
    const list = byShow.get(c[iShow]) ?? [];
    list.push({ start: Number(c[iStart]) * 1000, end: Number(c[iEnd]) * 1000, who: c[iSpk] });
    byShow.set(c[iShow], list);
  }
  return byShow;
}

// Replay the shipped Stop-time decision (emitHdbscanTurns) with production helpers, so the
// regression path cannot drift from the split guard, rescue, blend demotion and folding.
// gen_clustering_baseline.mjs takes the same steps; change both together.
function clusterLikeStop(segments: Array<{ embedding: Float32Array; committedSec: number; blended?: boolean }>) {
  const vectors = segments.map((s) => s.embedding);
  const committedSec = segments.map((s) => s.committedSec);
  const result = hdbscan(vectors, HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES, undefined, {
    weights: committedSec,
    minSeconds: HDBSCAN_KEEP_SPLIT_MIN_SECONDS,
    maxSimilarity: HDBSCAN_KEEP_SPLIT_MAX_SIMILARITY
  });
  const noise = result.noiseCount / segments.length;
  // Above the density gate, rescue coherent whole pools as one voice.
  let soloRescue = false;
  if (result.clusterCount === 0 || asksWhetherOneVoice(result, segments.length)) {
    const wholePool = buildProfile(
      segments.map((s, i) => ({ embedding: s.embedding, committedSec: s.committedSec, startMs: i })),
      segments.map((_, i) => i)
    );
    soloRescue = wholePool !== undefined && wholePool.coherence >= PROFILE_MIN_COHERENCE;
  }
  // A dump taken before cleanRatios existed carries no `blended`, so nothing is demoted
  // and the replay matches the pass that produced it.
  const folded = demoteBlendsAndFold({
    labels: soloRescue ? new Array<number>(segments.length).fill(0) : [...result.labels],
    vectors,
    committedSec,
    blended: segments.map((s) => s.blended === true),
    noiseCount: result.noiseCount,
    soloRescue
  });
  return { labels: folded.labels, noise, unplaced: folded.leftUnplaced / segments.length };
}

// Share of reference-covered segments landing in the cluster that owns their speaker.
function purityOf(labels: number[], owner: Array<string | undefined>): number {
  const counts = new Map<number, Map<string, number>>();
  let covered = 0;
  labels.forEach((label, i) => {
    const who = owner[i];
    if (who === undefined) return;
    covered += 1;
    const inner = counts.get(label) ?? new Map<string, number>();
    inner.set(who, (inner.get(who) ?? 0) + 1);
    counts.set(label, inner);
  });
  if (covered === 0) return 1;
  let correct = 0;
  for (const inner of counts.values()) {
    correct += Math.max(...inner.values());
  }
  return correct / covered;
}

const havePools = existsSync(POOLS) && existsSync(REFERENCE) && readdirSync(POOLS).some((f) => f.endsWith(".json"));

describe.skipIf(!havePools)("Stop-time clustering, against the saved pools", () => {
  const baseline = JSON.parse(readFileSync(BASELINE, "utf8")) as Baseline;
  const files = readdirSync(POOLS).filter((f) => f.endsWith(".json") && f !== "reference.csv");
  const REF: ReturnType<typeof referenceByShow> = havePools ? referenceByShow() : new Map();
  const matchShow = (file: string) => {
    const stem = path.basename(file).replace(/\.json$/, "");
    for (const key of REF.keys()) if (stem.includes(key) || key.includes(stem)) return key;
    const core = stem.replace(/^paevakaja-/, "").split("_")[0];
    for (const key of REF.keys()) if (core && key.includes(core)) return key;
    return undefined;
  };

  for (const file of files) {
    const expected = baseline[file];
    it.skipIf(!expected)(`${file} clusters as it did`, () => {
      const d = JSON.parse(readFileSync(path.join(POOLS, file), "utf8"));
      const dump = d?.diagnostics?.speakers?.dump ?? d?.diagnostics?.diarization?.dump;
      expect(dump, "pool has no embedding dump").toBeTruthy();
      const raw = Buffer.from(dump.embeddings, "base64");
      const flat = new Float32Array(raw.buffer, raw.byteOffset, dump.count * dump.dim);
      const segments = Array.from({ length: dump.count }, (_, i) => ({
        embedding: flat.subarray(i * dump.dim, (i + 1) * dump.dim),
        committedSec: dump.weights?.[i] ?? 0.5,
        blended: dump.blended?.[i] === 1
      }));

      const show = matchShow(file);
      const segs = show ? REF.get(show) : undefined;
      const firstStart = new Map<number, number>();
      for (const t of dump.turns) if (!firstStart.has(t.segmentIndex)) firstStart.set(t.segmentIndex, t.startMs);
      const owner: Array<string | undefined> = Array.from({ length: dump.count }, (_, i) => {
        const at = firstStart.get(i);
        if (at === undefined || !segs) return undefined;
        return segs.find((r) => r.start <= at && at <= r.end)?.who;
      });

      const { labels, noise, unplaced } = clusterLikeStop(segments);
      // Negatives are the unplaced, which are one bag rather than a speaker - counting them
      // as a cluster would make the fold's floor look like an extra person per pool.
      const clusters = new Set(labels.filter((label) => label >= 0)).size;
      const purity = purityOf(labels, owner);

      expect(Math.abs(clusters - expected.clusters), `clusters ${clusters}, baseline ${expected.clusters}`).toBeLessThanOrEqual(
        CLUSTER_TOLERANCE
      );
      expect(purity, `purity ${purity.toFixed(3)}, baseline ${expected.purity.toFixed(3)}`).toBeGreaterThan(
        expected.purity - PURITY_TOLERANCE
      );
      expect(Math.abs(noise - expected.noise), `noise ${noise.toFixed(3)}, baseline ${expected.noise.toFixed(3)}`).toBeLessThanOrEqual(
        NOISE_TOLERANCE
      );
      // Share of the pool the fold refused to place. Watched because it is the cost side of
      // the floor: a change that quietly doubles it is buying its purity with coverage.
      expect(
        Math.abs(unplaced - expected.unplaced),
        `unplaced ${unplaced.toFixed(3)}, baseline ${expected.unplaced.toFixed(3)}`
      ).toBeLessThanOrEqual(NOISE_TOLERANCE);
    });
  }
});
