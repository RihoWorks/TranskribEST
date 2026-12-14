import type * as ort from "onnxruntime-web";
import type { SpeakerInfo } from "../../types/messages/common";

export type SpeakerModel = {
  session: ort.InferenceSession;
  inputName: string;
  outputName: string;
};

export type SpeakerCluster = {
  info: Required<Pick<SpeakerInfo, "speakerId" | "speakerLabel">>;
  centroid: Float32Array;
  count: number;
};

export type DiartSpeaker = {
  sum: Float32Array;
  centroid: Float32Array;
  weight: number;
  lastSeenMs: number;
  // Segment indices currently assigned to this online id. Kept incrementally so a
  // rejected rolling-name retry does not rescan the growing recording.
  members: number[];
  // Set once this id has been folded into another. The entry stays so indices, which are
  // the labels, remain stable.
  mergedInto?: number;
  // Clean, unblended speech heard under this id, and the amount it had reached when a
  // stored name was last looked for. Together they decide when to look again.
  cleanSec: number;
  namedAtSec: number;
  // The stored name shown on this id's chip. Set once and not revised: a chip that changed
  // its mind would be worse than one that never spoke.
  name?: string;
};

export type LocalSpan = {
  startMs: number;
  endMs: number;
  startSample: number;
  endSample: number;
  startFrame: number;
  endFrame: number;
};

export type SampleRange = {
  startSample: number;
  endSample: number;
};

export type OfflineGroup = {
  members: number[];
  sum: Float32Array;
  centroid: Float32Array;
  weight: number;
};
