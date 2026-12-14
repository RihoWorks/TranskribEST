// Shared voice-gallery policy for both the speaker worker and background store.

// Reject near-identical prints so repeats cannot evict evidence from a different recording
// condition. Calibration is in docs/TUNING.md.
export const GALLERY_DUPLICATE_SIMILARITY = 0.97;
// Maximum distinct recording conditions retained per person.
export const GALLERY_MAX_PRINTS = 10;
