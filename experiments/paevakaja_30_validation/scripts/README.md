# Measurement tools

What lives here is a **tool**: something that will be run again. A script that answered its
question once, and whose answer now sits in a constant or in `docs/TUNING.md`, lives in
`../probes/` instead. The split is the only thing that makes either directory readable;
without it there were seventy-four files and no way to tell a harness from a leftover.

`probes/` is a sibling of this directory rather than a child, deliberately. Every script
here computes the repo root as `new URL("../../../", import.meta.url)` and reads material as
`"../out/pools"`, so keeping the depth equal meant moving fifty files without editing one.

Nothing here is part of the extension build. They bundle `src/` with esbuild and run it in
Node, which is why a threshold question costs a second instead of an evening of listening.

## Building the material

| | |
|---|---|
| `decode_audio.py` | FLAC → raw float32, 16 kHz mono. What the extension gets from a tab. |
| `make_pool.mjs` | An embedding pool from a file, driving the shipped worker. No browser, no real time, ~3× faster than listening. |
| `make_pools_batch.mjs` | Every annotated episode that has no pool yet. Resumable — rerun it and it continues. |
| `pool_fidelity.mjs` | Does an offline pool answer the same question as a captured one? Clusters both, scores both against the annotation. |
| `prepare_manifest.py` | The episode list for a validation run. |
| `fetch_err_transcripts.py` | ERR's own transcripts, for the ASR comparison. |
| `convert_transcriber_exports.py` | Transcript exports → the segment table the evaluators read. |
| `summarize_transcriber_exports.py` | One row per export: speakers, lines, timing health. |

## Asking what the shipped code decides

Each of these bundles the real `src/workers/speaker/*.ts` rather than re-implementing it.
A replay that drifts from the thing it replays is worse than no replay, because it reports
green.

| | |
|---|---|
| `identify_replay.mjs` | The shipped identification pass over a saved pool, against any store, at any threshold. |
| `identify_store.mjs` | The same, over every pool, against the user's own exported store. |
| `cross_show_truth.mjs` | Genuine vs impostor distributions from the annotation — the only place the naming bar is measured against truth. |
| `store_size_far.mjs` | How the best-of-N score climbs with store size. Read its header before trusting the rate. |
| `false_accept.mjs` | Why a particular cluster cleared the bar: raw cosine beside the normalised score. |

## Scoring against the annotation

| | |
|---|---|
| `evaluate_der.py` | Proper DER — one optimal one-to-one mapping, over-clustering counts against you. |
| `evaluate_diarization_against_reference.py` | The looser best-match scoring. Over-clustering is free here; use it knowingly. |
| `evaluate_asr_against_err.py` | WER against ERR's own transcripts. |
| `split_words.py` | Words still cut in half after repair, against ERR's text, each with the reason the repair left it. |
| `score_transcript_clusters.py` | Cluster quality per episode. |
| `purity_coverage.py` | Purity against how much of the episode is covered. |

## Producing something the extension ships

These write files that are committed. Run them deliberately; the diff is the record.

| | |
|---|---|
| `gen_clustering_baseline.mjs` | `src/workers/speaker/clustering.baseline.json`, which the regression test compares against. |
| `build_cohort.mjs` | `public/models/cohort/cohort.bin`, the AS-norm impostor cohort. |
| `build_wordlist.py` | The Estonian wordlist used to repair words the recogniser cut in half. |

## Batch running

`run_batch.example.ps1` and `run_extension_batch.example.ps1` are examples, not runnable as
they stand — they carry machine-local paths. The extension one is the automation that ran
aground on tab binding; `make_pool.mjs` is the route that does not need a tab at all.
