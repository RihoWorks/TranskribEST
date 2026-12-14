import type { StoredSpeakerProfile } from "../types/messages/speaker";

const STORAGE_VERSION = 2;

type QuantizedCentroid = {
  encoding: "int8";
  scale: number;
  data: string;
};

type PersistedSpeakerProfile = Omit<StoredSpeakerProfile, "centroid"> & {
  centroid: QuantizedCentroid;
};

type PersistedVoiceStore = {
  version: typeof STORAGE_VERSION;
  profiles: PersistedSpeakerProfile[];
};

export type DecodedVoiceStore = {
  profiles: StoredSpeakerProfile[];
  needsMigration: boolean;
};

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary);
}

function base64ToBytes(data: string): Uint8Array {
  const binary = atob(data);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function quantizeCentroid(centroid: number[]): QuantizedCentroid {
  let maxAbs = 0;
  for (const value of centroid) {
    maxAbs = Math.max(maxAbs, Math.abs(value));
  }
  const scale = maxAbs > 0 ? maxAbs / 127 : 1;
  const bytes = new Uint8Array(centroid.length);
  for (let index = 0; index < centroid.length; index += 1) {
    const quantized = Math.max(-127, Math.min(127, Math.round(centroid[index] / scale)));
    bytes[index] = quantized & 0xff;
  }
  return { encoding: "int8", scale, data: bytesToBase64(bytes) };
}

function dequantizeCentroid(centroid: QuantizedCentroid): number[] {
  const bytes = base64ToBytes(centroid.data);
  const values = Array.from(bytes, (byte) => ((byte << 24) >> 24) * centroid.scale);
  // Every stored centroid is a unit vector, and `cosineSimilarity` is a bare dot product
  // that relies on it - so does the naming bar, the gallery bar and coherence, all
  // calibrated against unit vectors. Rounding each component breaks that by a little.
  // Restoring the norm here keeps the one place vectors are reconstructed from being the
  // one place the invariant quietly does not hold.
  let norm = 0;
  for (const value of values) {
    norm += value * value;
  }
  norm = Math.sqrt(norm);
  if (!Number.isFinite(norm) || norm === 0) {
    return values;
  }
  return values.map((value) => value / norm);
}

function isQuantizedCentroid(value: unknown): value is QuantizedCentroid {
  if (!value || typeof value !== "object") {
    return false;
  }
  const centroid = value as Partial<QuantizedCentroid>;
  return centroid.encoding === "int8" && typeof centroid.scale === "number" && typeof centroid.data === "string";
}

export function encodeVoiceStore(profiles: StoredSpeakerProfile[]): PersistedVoiceStore {
  return {
    version: STORAGE_VERSION,
    profiles: profiles.map((profile) => ({ ...profile, centroid: quantizeCentroid(profile.centroid) }))
  };
}

export function decodeVoiceStore(value: unknown): DecodedVoiceStore {
  if (Array.isArray(value)) {
    return { profiles: value as StoredSpeakerProfile[], needsMigration: true };
  }
  if (!value || typeof value !== "object") {
    return { profiles: [], needsMigration: false };
  }
  const stored = value as Partial<PersistedVoiceStore>;
  if (stored.version !== STORAGE_VERSION || !Array.isArray(stored.profiles)) {
    return { profiles: [], needsMigration: false };
  }
  const profiles: StoredSpeakerProfile[] = [];
  for (const profile of stored.profiles) {
    if (isQuantizedCentroid(profile.centroid)) {
      profiles.push({ ...profile, centroid: dequantizeCentroid(profile.centroid) });
    }
  }
  return { profiles, needsMigration: false };
}
