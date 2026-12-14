import type { SpeakerInfo } from "../../types/messages/common";
import { cosineSimilarity, displayConfidence, normalizeVector } from "../../voice/math";
import {
  ACTIVE_STICKY_THRESHOLD,
  MAX_SPEAKERS,
  NEW_SPEAKER_THRESHOLD,
  PROBE_CONFIRM_HITS,
  SEGMENT_CONFIRM_HITS,
  SWITCH_MARGIN
} from "./constants";
import type { SpeakerCluster } from "./types";

type AttributionType = "PROBE_SPEAKER" | "ATTRIBUTE_SEGMENT";

type SpeakerDecision = {
  speaker: Required<Pick<SpeakerInfo, "speakerId" | "speakerLabel">>;
  previousSpeaker: SpeakerInfo;
  speakerChanged: boolean;
  confidence: number;
};

type ClusterDecision = {
  cluster: SpeakerCluster;
  previousCluster: SpeakerCluster | undefined;
  confidence: number;
  updateWeight: number;
};

export class OnlineSpeakerTracker {
  private clusters: SpeakerCluster[] = [];
  private activeSpeakerId: string | undefined;
  private candidateSpeakerId: string | undefined;
  private candidateHits = 0;

  reset() {
    this.clusters = [];
    this.activeSpeakerId = undefined;
    this.clearCandidate();
  }

  getActiveSpeaker(): Required<Pick<SpeakerInfo, "speakerId" | "speakerLabel">> | undefined {
    return this.getActiveCluster()?.info;
  }

  fallbackDecision(): SpeakerDecision {
    const previousSpeaker = this.getActiveSpeaker();
    const speaker = previousSpeaker ?? this.createFallbackSpeaker();
    this.activeSpeakerId = speaker.speakerId;
    return {
      speaker,
      previousSpeaker: previousSpeaker ?? speaker,
      speakerChanged: false,
      confidence: 0
    };
  }

  attribute(embedding: Float32Array, type: AttributionType, targetSpeakerCount: number): SpeakerDecision {
    const decision = this.chooseSpeaker(embedding, type, targetSpeakerCount);
    this.activeSpeakerId = decision.cluster.info.speakerId;
    this.updateCluster(decision.cluster, embedding, decision.updateWeight);
    const previousSpeaker = decision.previousCluster?.info ?? decision.cluster.info;
    return {
      speaker: decision.cluster.info,
      previousSpeaker,
      speakerChanged: Boolean(decision.previousCluster && decision.previousCluster.info.speakerId !== decision.cluster.info.speakerId),
      confidence: decision.confidence
    };
  }

  private findBestCluster(embedding: Float32Array): { cluster: SpeakerCluster; similarity: number } | undefined {
    let best: { cluster: SpeakerCluster; similarity: number } | undefined;
    for (const cluster of this.clusters) {
      const similarity = cosineSimilarity(embedding, cluster.centroid);
      if (!best || similarity > best.similarity) {
        best = { cluster, similarity };
      }
    }
    return best;
  }

  private chooseSpeaker(embedding: Float32Array, type: AttributionType, targetSpeakerCount: number): ClusterDecision {
    const previousCluster = this.getActiveCluster();
    const best = this.findBestCluster(embedding);

    if (!best) {
      const cluster = this.createCluster(embedding);
      this.clearCandidate();
      return { cluster, previousCluster, confidence: 0.55, updateWeight: 0.25 };
    }

    const activeSimilarity = previousCluster ? cosineSimilarity(embedding, previousCluster.centroid) : -1;
    const bestIsActive = previousCluster?.info.speakerId === best.cluster.info.speakerId;
    if (
      activeSimilarity >= ACTIVE_STICKY_THRESHOLD &&
      (bestIsActive || (previousCluster && best.similarity - activeSimilarity < SWITCH_MARGIN))
    ) {
      this.clearCandidate();
      return {
        cluster: previousCluster ?? best.cluster,
        previousCluster,
        confidence: displayConfidence(Math.max(best.similarity, activeSimilarity)),
        updateWeight: type === "PROBE_SPEAKER" ? 0.12 : 0.18
      };
    }

    const maxSpeakers = targetSpeakerCount > 0 ? Math.min(targetSpeakerCount, MAX_SPEAKERS) : MAX_SPEAKERS;
    const shouldCreateNew = best.similarity < NEW_SPEAKER_THRESHOLD && this.clusters.length < maxSpeakers;
    const requiredHits = type === "PROBE_SPEAKER" ? PROBE_CONFIRM_HITS : SEGMENT_CONFIRM_HITS;
    const candidateKey = shouldCreateNew ? "__new_speaker__" : best.cluster.info.speakerId;
    const hits = this.noteCandidate(candidateKey);

    if (hits < requiredHits && previousCluster) {
      return {
        cluster: previousCluster,
        previousCluster,
        confidence: displayConfidence(activeSimilarity > 0 ? activeSimilarity : best.similarity),
        updateWeight: 0.04
      };
    }

    this.clearCandidate();
    const target = shouldCreateNew ? this.createCluster(embedding) : best.cluster;
    return {
      cluster: target,
      previousCluster,
      confidence: shouldCreateNew ? 0.45 : displayConfidence(best.similarity),
      updateWeight: shouldCreateNew ? 0.25 : 0.18
    };
  }

  private createCluster(embedding: Float32Array): SpeakerCluster {
    const number = this.clusters.length + 1;
    const cluster = {
      info: { speakerId: `speaker-${number}`, speakerLabel: `Kõneleja ${number}` },
      centroid: embedding.slice(),
      count: 0
    };
    this.clusters.push(cluster);
    return cluster;
  }

  private updateCluster(cluster: SpeakerCluster, embedding: Float32Array, maxWeight: number) {
    const weight = Math.min(maxWeight, 1 / Math.max(2, cluster.count + 1));
    for (let index = 0; index < cluster.centroid.length; index += 1) {
      cluster.centroid[index] = cluster.centroid[index] * (1 - weight) + embedding[index] * weight;
    }
    cluster.centroid = normalizeVector(cluster.centroid);
    cluster.count += 1;
  }

  private getActiveCluster(): SpeakerCluster | undefined {
    return this.clusters.find((cluster) => cluster.info.speakerId === this.activeSpeakerId);
  }

  private createFallbackSpeaker(): Required<Pick<SpeakerInfo, "speakerId" | "speakerLabel">> {
    return this.clusters[0]?.info ?? { speakerId: "speaker-1", speakerLabel: "Kõneleja 1" };
  }

  private noteCandidate(speakerId: string): number {
    if (this.candidateSpeakerId === speakerId) {
      this.candidateHits += 1;
    } else {
      this.candidateSpeakerId = speakerId;
      this.candidateHits = 1;
    }
    return this.candidateHits;
  }

  private clearCandidate() {
    this.candidateSpeakerId = undefined;
    this.candidateHits = 0;
  }
}
