// Identify finished recording clusters and conservatively update the voice store. The logic
// is pure over an explicit store snapshot so it can be replayed and cannot partially mutate
// worker state.

import { groupByIdentity, identityCentroid, identityKey, prunePrints } from "../../voice/gallery";
import { cosineSimilarity, normalizeVector } from "../../voice/math";
import { buildProfile, longRunMembers } from "./profiles";
import type { SpeakerProfile } from "./registry";
import {
  GALLERY_ADD_MIN_SIMILARITY,
  GALLERY_ADD_THRESHOLD,
  GALLERY_DUPLICATE_SIMILARITY,
  GALLERY_MAX_PRINTS,
  IDENTIFY_COSINE_THRESHOLD,
  IDENTIFY_SUGGEST_THRESHOLD,
  LOG_IDENTIFICATION,
  PROFILE_MIN_COHERENCE,
  PROFILE_MIN_RUN_SECONDS,
  REGISTRY_MIN_PROFILE_SECONDS
} from "./constants";

// What identification needs from the worker, and nothing else.
export type IdentifyContext = {
  known: SpeakerProfile[];
};

export type IdentifyResult = {
  matches: Map<number, ProfileMatch>;
  // Prints this pass refused to write but is offering to the user. Unnamed on purpose - see
  // offerRefusedPrints.
  offers: SpeakerProfile[];
  // The stored voices as they stand AFTER this pass: new profiles for unknown speakers,
  // prints added to matched identities, and pruning applied. The caller replaces its list
  // with this one.
  known: SpeakerProfile[];
};

export type ProfileMatch = {
  profileIds: string[];
  // What THIS pass wrote to the store for this speaker - a new profile, or a print added
  // to a matched identity. Kept apart from profileIds so a wrong name can be undone
  // without taking out prints that earlier recordings earned.
  learnedIds?: string[];
  name?: string;
  // A stored voice this cluster came close to without reaching the bar. Never applied - the
  // panel marks the speaker and offers it, and only a click turns it into a name.
  suggestedName?: string;
  notRemembered?: "short" | "mixed";
  // A print this pass built, recognised as this person, and then refused to write. Offered
  // to the user instead of thrown away; see offerRefusedPrints().
  offeredId?: string;
};

export type LearnProposal = {
  group: number;
  key: string;
  name?: string;
  // Absent when the cluster is not worth learning from at all - too little clean speech,
  // or more than one voice in it.
  print?: { centroid: Float32Array; seconds: number; coherence: number };
  // How near the PRINT came to the identity it claims - the thing that would be written.
  agreement: number;
  // The whole cluster, and how near it came to the identity it claims. Not the print: this
  // pair exists to compare rival claims with each other, and the print has already had the
  // interrupted speech filtered out of it, differently for each cluster.
  centroid: Float32Array;
  similarity: number;
};

// Resolve several clusters claiming one identity. If they agree with each other more than
// with the stored voice, treat them as one diarization split and learn from the cleanest
// substantial piece; otherwise learn from none of the rival claims.
export function resolveRivalClaims(rivals: LearnProposal[]): LearnProposal | undefined {
  // The weakest pair, not the average: with three claims, one stranger among two halves of
  // the host must not be carried in by the two halves agreeing with each other.
  let weakest = 1;
  for (let i = 0; i < rivals.length; i += 1) {
    for (let j = i + 1; j < rivals.length; j += 1) {
      weakest = Math.min(weakest, cosineSimilarity(rivals[i].centroid, rivals[j].centroid));
    }
  }
  const nearest = Math.max(...rivals.map((rival) => rival.similarity));
  // Require both absolute coherence and a relative nearest-cluster advantage.
  if (weakest < PROFILE_MIN_COHERENCE || weakest < nearest) {
    if (LOG_IDENTIFICATION) {
      console.warn(
        `[TranskribEST][diar]   no print kept for ${rivals[0].name ?? rivals[0].key}: ` +
          `${rivals.length} clusters matched them but agree only ${weakest.toFixed(3)} with each other ` +
          `(they reach ${nearest.toFixed(3)} to the stored voice), so they are different people and one match is wrong`
      );
    }
    return undefined;
  }
  // One person, cut up. Learn from the fullest piece - by clean seconds, not by the better
  // score. The scores that raised this question were 3.93 and 3.92, which is not a ranking.
  let best: LearnProposal | undefined;
  for (const rival of rivals) {
    if (rival.print && (!best || rival.print.seconds > (best.print?.seconds ?? 0))) {
      best = rival;
    }
  }
  if (LOG_IDENTIFICATION) {
    console.warn(
      `[TranskribEST][diar]   ${rivals.length} clusters matched ${rivals[0].name ?? rivals[0].key} and agree ` +
        `${weakest.toFixed(3)} with each other - one voice the diarizer split, ` +
        (best ? `learning from the fullest (${best.print?.seconds.toFixed(1)}s)` : "but none of them is clean enough to learn from")
    );
  }
  return best;
}

// Decide what this recording may teach the store only after all clusters are matched.
// Conservative batch admission prevents one false match from poisoning an identity and
// making future false matches easier; refusing an update does not prevent recognition.
function learnFromMatches(
  proposals: LearnProposal[],
  out: Map<number, ProfileMatch>,
  known: SpeakerProfile[],
  duplicates: Set<number>
): void {
  // Count claims by displayed name, not identity key, because duplicate stored identities
  // with the same name are still the same person to the user.
  const personOf = (proposal: LearnProposal) => proposal.name ?? proposal.key;
  const claims = new Map<string, LearnProposal[]>();
  for (const proposal of proposals) {
    const rivals = claims.get(personOf(proposal));
    if (rivals) {
      rivals.push(proposal);
    } else {
      claims.set(personOf(proposal), [proposal]);
    }
  }
  // Resolve competing claims once per person; a per-match rule cannot detect several
  // clusters trying to update the same identity.
  const chosen = new Map<string, LearnProposal | undefined>();
  for (const [person, rivals] of claims) {
    chosen.set(person, rivals.length === 1 ? rivals[0] : resolveRivalClaims(rivals));
  }
  for (const proposal of proposals) {
    // Silently, because resolveRivalClaims has already said once why this person is not
    // being learned from - or which of their clusters is.
    if (chosen.get(personOf(proposal)) !== proposal) {
      continue;
    }
    const print = proposal.print;
    if (!print || proposal.similarity < GALLERY_ADD_THRESHOLD || proposal.agreement < GALLERY_ADD_MIN_SIMILARITY) {
      if (LOG_IDENTIFICATION) {
        console.warn(
          `[TranskribEST][diar]   no print kept for ${proposal.name ?? proposal.key}: ` +
            (!print
              ? "too little clean single-voice speech in the cluster"
              : proposal.similarity < GALLERY_ADD_THRESHOLD
                ? `cos ${proposal.similarity.toFixed(3)} is under the ${GALLERY_ADD_THRESHOLD} needed to write`
                : `agrees only ${proposal.agreement.toFixed(3)} with the prints it would join, under ${GALLERY_ADD_MIN_SIMILARITY}`)
        );
      }
      continue;
    }
    const family = known.filter((profile) => identityKey(profile) === proposal.key);
    if (family.length === 0) {
      continue;
    }
    const added: SpeakerProfile = {
      id: `voice-${Date.now().toString(36)}-${known.length}`,
      centroid: print.centroid,
      seconds: print.seconds,
      lastHeardAt: Date.now(),
      identity: proposal.key,
      // The name goes on every print of a named identity, not only the first one: pruning
      // must be free to drop any print, and dropUnnamedStoredVoices sweeps unnamed
      // profiles at startup, so an unnamed print would not survive the next launch.
      ...(proposal.name ? { name: proposal.name } : {})
    };
    // Reject duplicate evidence before it can displace a distinct recording condition.
    let nearest = -Infinity;
    for (const sibling of family) {
      nearest = Math.max(nearest, cosineSimilarity(added.centroid, sibling.centroid));
    }
    if (nearest >= GALLERY_DUPLICATE_SIMILARITY) {
      if (LOG_IDENTIFICATION) {
        console.warn(
          `[TranskribEST][diar]   no print kept for ${proposal.name ?? proposal.key}: ` +
            `it agrees ${nearest.toFixed(3)} with one they already have, over ${GALLERY_DUPLICATE_SIMILARITY} - nothing new in it`
        );
      }
      duplicates.add(proposal.group);
      continue;
    }
    // Reject additions that would make the identity gallery internally incoherent.
    const grown = [...family, added];
    const coherence = galleryCoherence(grown);
    if (coherence < PROFILE_MIN_COHERENCE) {
      if (LOG_IDENTIFICATION) {
        console.warn(
          `[TranskribEST][diar]   no print kept for ${proposal.name ?? proposal.key}: ` +
            `it would drop their prints' agreement to ${coherence.toFixed(3)}, under ${PROFILE_MIN_COHERENCE}`
        );
      }
      continue;
    }
    known.push(added);
    const keep = new Set(prunePrints(grown, GALLERY_MAX_PRINTS).map((profile) => profile.id));
    for (let i = known.length - 1; i >= 0; i -= 1) {
      const candidate = known[i];
      if (identityKey(candidate) === proposal.key && !keep.has(candidate.id)) {
        known.splice(i, 1);
      }
    }
    const entry = out.get(proposal.group);
    if (entry) {
      entry.profileIds = known.filter((p) => identityKey(p) === proposal.key).map((p) => p.id);
      entry.learnedIds = [added.id];
    }
    if (LOG_IDENTIFICATION) {
      console.warn(
        `[TranskribEST][diar]   + print for ${proposal.name ?? proposal.key}: ` +
          `${print.seconds.toFixed(1)}s, agrees ${proposal.agreement.toFixed(3)}, ` +
          `their ${grown.length} prints hold together at ${coherence.toFixed(3)}`
      );
    }
  }
}

// Offer conservative write refusals to the user instead of discarding useful evidence.
// Offers remain unnamed and outside the working gallery until explicitly accepted.
function offerRefusedPrints(
  proposals: LearnProposal[],
  out: Map<number, ProfileMatch>,
  offers: SpeakerProfile[],
  duplicates: Set<number>
): void {
  for (const proposal of proposals) {
    const entry = out.get(proposal.group);
    // Only where there is something to offer AND somebody to offer it to. Without a name
    // the panel has nothing to put in the sentence, and an unnamed identity is one the user
    // has never confirmed exists.
    if (!entry || !proposal.name || !proposal.print || entry.learnedIds?.length || duplicates.has(proposal.group)) {
      continue;
    }
    const offered: SpeakerProfile = {
      id: `voice-${Date.now().toString(36)}-offer-${offers.length}`,
      centroid: proposal.print.centroid,
      seconds: proposal.print.seconds,
      lastHeardAt: Date.now()
    };
    offers.push(offered);
    entry.offeredId = offered.id;
  }
}

// How well an identity's prints agree with each other: the weighted mean cosine of each to
// their own centroid, the same measure PROFILE_MIN_COHERENCE applies within a cluster.
function galleryCoherence(prints: SpeakerProfile[]): number {
  if (prints.length < 2) {
    return 1;
  }
  const centre = identityCentroid(prints);
  let weighted = 0;
  let total = 0;
  for (const print of prints) {
    const weight = Math.max(print.seconds, 0.1);
    weighted += cosineSimilarity(print.centroid, centre) * weight;
    total += weight;
  }
  return total > 0 ? weighted / total : 0;
}

// The nearest stored person to a centroid. Scored once per person, not per print, so
// identities with more history do not get more chances to pass the false-accept threshold.
// Plain cosine; AS-norm reversed a genuine/impostor ordering on the validation store.
// See docs/TUNING.md, "AS-norm, removed".
export function bestIdentityMatch(
  centroid: Float32Array,
  known: SpeakerProfile[]
): { key: string; prints: SpeakerProfile[]; name?: string; centroid: Float32Array; similarity: number } | undefined {
  let best: { key: string; prints: SpeakerProfile[]; name?: string; centroid: Float32Array; similarity: number } | undefined;
  for (const [key, prints] of groupByIdentity(known)) {
    const vector = identityCentroid(prints);
    const similarity = cosineSimilarity(centroid, vector);
    if (!best || similarity > best.similarity) {
      best = { key, prints, name: prints.find((p) => p.name)?.name, centroid: vector, similarity };
    }
  }
  return best;
}

// A name for a speaker the rolling pass is still collecting, shown on the chip before Stop.
// Same two bars the final pass applies - the naming cosine and whole-cluster coherence -
// over one online id's segments instead of a finished cluster. Nothing is stored and nothing
// is offered: this only decides what the chip says while the capture runs.
export function nameRollingSpeaker(
  segments: Array<{ embedding: Float32Array; committedSec: number }>,
  members: number[],
  known: SpeakerProfile[]
): { name: string; similarity: number } | undefined {
  const profile = buildProfile(segments, members);
  if (!profile) {
    return undefined;
  }
  const match = bestIdentityMatch(profile.centroid, known);
  if (!match?.name || match.similarity < IDENTIFY_COSINE_THRESHOLD) {
    return undefined;
  }
  // An id holding two voices may match one of them, and the name would then sit on
  // everybody's lines until Stop.
  if (profile.coherence < PROFILE_MIN_COHERENCE) {
    return undefined;
  }
  return { name: match.name, similarity: match.similarity };
}

// Match finished clusters against stored identities and learn unknown voices. Identity
// centroids always use original embeddings because per-recording projected spaces are not
// comparable across recordings.
export function identifyClusters(
  segments: Array<{ embedding: Float32Array; committedSec: number; blended?: boolean }>,
  groupOf: number[],
  groups: number[],
  startMs: number[],
  context: IdentifyContext
): IdentifyResult {
  // Copied, not aliased: the caller's list must not change under it if this pass throws
  // half way through. It replaces its own reference with the returned one.
  const known = [...context.known];
  const out = new Map<number, ProfileMatch>();
  const offers: SpeakerProfile[] = [];
  const dimension = segments[0]?.embedding.length ?? 0;
  if (dimension === 0) {
    return { matches: out, offers, known };
  }
  // Segments sitting inside a long enough uninterrupted run of their own speaker. The
  // MATCHING below still uses the whole cluster - that decision is about this recording and
  // is measured as it stands - but what gets STORED is built from these alone.
  const profileSegments = segments.map((segment, index) => ({
    embedding: segment.embedding,
    committedSec: segment.committedSec,
    startMs: startMs[index]
  }));
  const longRuns = longRunMembers(profileSegments, (index) => groupOf[index], PROFILE_MIN_RUN_SECONDS);
  // Folded blend segments may label this recording but must not become permanent voice
  // evidence. Matching still evaluates the whole cluster as observed.
  const cleanMembers = new Set([...longRuns].filter((index) => !segments[index]?.blended));
  // Every cluster that matched somebody, with what it would contribute if it were allowed
  // to. Collected rather than acted on, so learnFromMatches() below can weigh them against
  // each other instead of one at a time.
  const proposals: LearnProposal[] = [];
  for (const group of groups) {
    const members: number[] = [];
    for (let index = 0; index < groupOf.length; index += 1) {
      if (groupOf[index] === group) {
        members.push(index);
      }
    }
    if (members.length === 0) {
      continue;
    }
    const sum = new Float32Array(dimension);
    let seconds = 0;
    for (const member of members) {
      const weight = Math.max(segments[member].committedSec, 0.1);
      seconds += segments[member].committedSec;
      for (let d = 0; d < dimension; d += 1) {
        sum[d] += segments[member].embedding[d] * weight;
      }
    }
    const centroid = normalizeVector(sum);

    const bar = IDENTIFY_COSINE_THRESHOLD;
    const match = bestIdentityMatch(centroid, known);
    const bestKey = match?.key;
    const bestSimilarity = match?.similarity ?? -Infinity;
    const bestCentroid = match?.centroid;
    // Log the match at its decision point so stale UI labels and profile mismatches remain
    // distinguishable. Gated because it includes names.
    const nearestPrints = match?.prints;
    const nearestName = match?.name;
    if (LOG_IDENTIFICATION) {
      console.warn(
        `[TranskribEST][diar] cluster ${group} (${seconds.toFixed(0)}s) -> ` +
          (nearestPrints
            ? `${nearestName ?? `(unnamed ${bestKey})`}` +
              (nearestPrints.length > 1 ? ` [${nearestPrints.length} prints]` : "") +
              ` cos ${bestSimilarity.toFixed(3)}` +
              (bestSimilarity >= bar
                ? " MATCH"
                : `, below ${bar} - ${seconds < REGISTRY_MIN_PROFILE_SECONDS ? "too short to remember" : "new profile"}`)
            : "no stored voices to compare against")
      );
    }

    // Both unknown and matched speakers need the clean long-run profile candidate.
    const print = buildProfile(profileSegments, members.filter((index) => cleanMembers.has(index)));

    if (bestKey !== undefined && nearestPrints && bestSimilarity >= bar) {
      // Name only a coherent whole cluster. A mixed centroid may match one constituent and
      // would otherwise apply that person's name to every row in the cluster.
      const wholeCluster = buildProfile(profileSegments, members);
      if (!wholeCluster || wholeCluster.coherence < PROFILE_MIN_COHERENCE) {
        if (LOG_IDENTIFICATION) {
          console.warn(
            `[TranskribEST][diar] cluster ${group} matched ${nearestName ?? bestKey} at ` +
              `cos ${bestSimilarity.toFixed(3)} but is NOT named: coherence ` +
              `${(wholeCluster?.coherence ?? 0).toFixed(3)} is below ${PROFILE_MIN_COHERENCE} - it holds more than one voice`
          );
        }
        out.set(group, { profileIds: [], notRemembered: "mixed" });
        continue;
      }
      // Defer learning until all clusters are known so duplicate claims can disqualify it.
      const admissible =
        print && print.seconds >= REGISTRY_MIN_PROFILE_SECONDS && print.coherence >= PROFILE_MIN_COHERENCE;
      const agreement = print && bestCentroid ? cosineSimilarity(print.centroid, bestCentroid) : 0;
      proposals.push({
        group,
        key: bestKey,
        name: nearestName,
        print: admissible ? print : undefined,
        agreement,
        centroid,
        similarity: bestSimilarity
      });
      out.set(group, {
        profileIds: nearestPrints.map((p) => p.id),
        ...(nearestName ? { name: nearestName } : {})
      });
      continue;
    }
    // Nobody we know - but near enough to somebody that the panel should ask. Carried into
    // every exit below, because a suggestion says nothing about whether this cluster is
    // worth storing; those are separate questions with separate answers.
    const suggestion =
      nearestName !== undefined && bestSimilarity >= IDENTIFY_SUGGEST_THRESHOLD
        ? { suggestedName: nearestName }
        : undefined;
    if (LOG_IDENTIFICATION && suggestion) {
      console.warn(
        `[TranskribEST][diar] cluster ${group} is NOT ${nearestName} at cos ` +
          `${bestSimilarity.toFixed(3)}, under ${IDENTIFY_COSINE_THRESHOLD} - offering the name instead`
      );
    }
    // Apply storage gates to the clean long-run print that will actually be persisted.
    if (!print || print.seconds < REGISTRY_MIN_PROFILE_SECONDS) {
      console.warn(
        `[TranskribEST][diar] cluster ${group} (${seconds.toFixed(0)}s) NOT remembered:` +
          ` only ${(print?.seconds ?? 0).toFixed(1)}s of it is uninterrupted speech, under ${REGISTRY_MIN_PROFILE_SECONDS}s`
      );
      out.set(group, { profileIds: [], notRemembered: "short", ...suggestion });
      continue;
    }
    // Persist only coherent single-voice clusters; a mixed centroid would become a
    // permanent false identity. Report refusal so a later rename is not silently lost.
    if (print.coherence < PROFILE_MIN_COHERENCE) {
      console.warn(
        `[TranskribEST][diar] cluster ${group} (${seconds.toFixed(0)}s, ${print.seconds.toFixed(1)}s uninterrupted)` +
          ` NOT remembered: coherence ${print.coherence.toFixed(3)} is below ${PROFILE_MIN_COHERENCE} - it holds more than one voice`
      );
      out.set(group, { profileIds: [], notRemembered: "mixed", ...suggestion });
      continue;
    }
    const profile: SpeakerProfile = {
      id: `voice-${Date.now().toString(36)}-${known.length}`,
      centroid: print.centroid,
      seconds: print.seconds,
      lastHeardAt: Date.now()
    };
    known.push(profile);
    out.set(group, { profileIds: [profile.id], learnedIds: [profile.id], ...suggestion });
  }
  // Groups whose print was refused for saying nothing new. Collected so the offer below
  // can skip them: the user has that print already.
  const duplicates = new Set<number>();
  learnFromMatches(proposals, out, known, duplicates);
  offerRefusedPrints(proposals, out, offers, duplicates);
  return { matches: out, offers, known };
}

