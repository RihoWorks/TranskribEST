# Settled probes

Each of these answered one question. The answer is now a constant in
`src/workers/speaker/constants.ts` or a chapter in `docs/TUNING.md`, and the script itself
is not expected to be run again. They are kept because a number without the thing that
produced it is a claim rather than a result — several of them are the only record of how a
threshold was chosen, and three of them are records of ideas that did NOT work, which is
what stops the same idea being tried twice.

Tools that are still used live in `../scripts/`. This directory is a sibling of it rather
than a child so that every path inside these files still resolves; nothing here was edited
when they were moved.

Most of them read pools from `../out/pools`, which is not in the repository.

## Thresholds and bars

| | |
|---|---|
| `accept_margin.mjs` | What cosine the old z-score bar of 3.0 actually admitted. |
| `cosine_floor.mjs` | Would a raw-cosine floor beside the AS-norm bar cost true matches? |
| `noise_fold_floor.mjs` | What folding every noise segment into its nearest cluster costs. Produced `NOISE_FOLD_MIN_SIMILARITY`. |
| `same_session_pairs.mjs` | Can two different people in one recording land within the registry threshold of each other? |
| `within_recording_margin.mjs` | Does a cluster stand out inside its own recording? |
| `enrol_growth.mjs` | Does a print get better with more material, and where does that stop? |
| `long_run_profiles.mjs` | Would building a print only from long runs make it cleaner? It would — this is why `longRunMembers` exists. |

## AS-norm, since removed

The whole normalisation scheme these measured was taken out on 2026-08-22. They are the
record of why it went in and why it came out again.

| | |
|---|---|
| `asnorm_threshold.mjs`, `asnorm_threshold_cohort.mjs` | Does AS-norm separate better than a raw cosine, and where does the bar go? |
| `raw_vs_norm.mjs` | Is AS-norm still earning its keep? The answer that removed it. |
| `cohort_leakage.mjs` | How much of the cohort's advantage was the evaluation speakers being in it. |
| `gender_pairs.mjs` | Do cross-gender pairs score high in a real store? They do not — cosine 0.225 against a bar of 0.75. |

## Clustering variants that were tried

| | |
|---|---|
| `validate_hdbscan.py` | Does HDBSCAN hold up across episodes, or was it fitted to one? |
| `hdbscan_probe.mjs`, `probe_bar.mjs` | What the shipped Stop-time path does with a pool, and how stable it is. |
| `spectral_variant.py` | Non-greedy clustering on the same pools. |
| `pca_variant.py`, `run_shipped_pca.mjs` | Cluster in a projected space instead of discarding segments. This one shipped. |
| `subsample_variant.py` | Is "subsample and assign the rest" the cheap way past the segment ceiling? |
| `rolling_registry.py`, `run_shipped_registry.mjs` | Rolling registry and sliding-window HDBSCAN against the Stop-time pass. |
| `recluster_history.mjs` | Does a clustering pass depend on the pass before it? |
| `replay_clustering.py` | Replay the clustering offline from an export's dump. |

## Cost and ceilings

| | |
|---|---|
| `bench_hdbscan_kernel.mjs` | Where the O(n²) time goes, and how much is memory layout. |
| `bench_pca_fit.mjs` | What fitting the projection costs in JS. |
| `time_hdbscan.mjs` | What the segment ceiling actually costs. |

## Clusters that are not one voice

| | |
|---|---|
| `mixed_clusters.mjs` | How often a Stop-time cluster holds two people — how often a name would be wrong. |
| `coherence.py`, `quiz_coherence.mjs` | Does cluster tightness separate one person from two? Produced `PROFILE_MIN_COHERENCE`. |
| `pool_gate.mjs` | What the coherence gate refuses, over the saved pools. |
| `tiny_clusters.mjs` | Are the small orthogonal clusters the jingle? |
| `solo_gate.mjs` | Solo recordings, where the truth is one speaker. |
| `noise_baseline.mjs` | What fraction of a pool HDBSCAN declines to place on normal material. |

## Voice memory, end to end

| | |
|---|---|
| `cross_session.mjs` | Does a voice heard in one recording get recognised in the next? |
| `name_memory.mjs` | The whole feature, end to end on the shipped code. |
| `verify_shipped_profiles.mjs` | The shipped print builder over the pools the decision was made on. |
| `registry_seconds.mjs` | Does the registry's book-keeping balance? |

## Transcript, timing and text

| | |
|---|---|
| `contested_lines.mjs`, `probe_lines.mjs` | How often a transcript line spans a speaker change. |
| `srt_verify.py`, `srt_onset_bias.py` | The SRT builder's cues, and how early they open. |
| `run_shipped_srt.mjs` | The SRT builder lifted out of `overlay.ts` and run over a real export. |
| `rejoin_split_words.py` | Repair words the recogniser cut in half, showing what changed. |
| `compare_vad_regions.py` | The VAD's regions against the line spans that ship. |

## Comparing runs

| | |
|---|---|
| `compare_runs.py` | Two exports of the same episode, paired. |
| `compare_pools.py` | The embedding pools of two runs of one episode. |
| `diagnose_diarization.py` | Why diarization is wrong, not just how wrong. |
