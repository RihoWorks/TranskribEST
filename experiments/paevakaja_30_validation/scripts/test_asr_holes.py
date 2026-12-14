import unittest

import numpy as np

from asr_holes import RATE, TAIL_PADDING_SECONDS, VARIANTS, replay


class Stream:
    def __init__(self):
        self.samples = 0
        self.padded = False

    def accept_waveform(self, rate, audio):
        self.samples += len(audio)
        self.padded = len(audio) == int(rate * TAIL_PADDING_SECONDS) and not audio.any()


class Recognizer:
    def __init__(self, *, final_text=True, endpoint_at=None, min_padded_seconds=0):
        self.final_text = final_text
        self.endpoint_at = endpoint_at
        self.min_padded_samples = min_padded_seconds * RATE

    def create_stream(self):
        return Stream()

    def reset(self, stream):
        stream.samples = 0
        stream.padded = False

    def is_ready(self, stream):
        return False

    def is_endpoint(self, stream):
        return self.endpoint_at is not None and stream.samples >= self.endpoint_at * RATE

    def get_result(self, stream):
        if self.final_text and stream.padded and stream.samples > int(RATE * TAIL_PADDING_SECONDS):
            if stream.samples >= self.min_padded_samples:
                return "words"
        return ""


class ReplayGapTest(unittest.TestCase):
    def test_endpoint_closes_and_counts_the_gap(self):
        rec = Recognizer(endpoint_at=5)
        gaps, segments, counts, _ = replay(rec, np.full(5 * RATE, 0.25), VARIANTS["shipped"], 32)
        self.assertEqual(gaps, [(0, 5, 0)])
        self.assertEqual(counts["endpoints"], 1)
        self.assertEqual(segments, [(5, "words")])

    def test_stuck_switch_counts_the_gap_when_padding_first_produces_text(self):
        rec = Recognizer(min_padded_seconds=6)
        gaps, segments, counts, _ = replay(rec, np.full(7 * RATE, 0.25), VARIANTS["fresh-replay-empty"], 32)
        self.assertEqual(gaps, [(0, 6, 0)])
        self.assertEqual(segments, [(6, "words")])
        self.assertEqual(counts["stuck"], 2)

    def test_end_of_file_gap_is_counted_once_with_or_without_final_text(self):
        for final_text in (True, False):
            with self.subTest(final_text=final_text):
                gaps, segments, _, _ = replay(
                    Recognizer(final_text=final_text), np.full(8 * RATE, 0.25), VARIANTS["no-reset"], 32
                )
                self.assertEqual(gaps, [(0, 8, 0)])
                self.assertEqual(segments, [(8, "words")] if final_text else [])

    def test_pause_reset_closes_and_counts_the_gap(self):
        rec = Recognizer()
        # A long loud stretch followed by just enough quiet to trigger the pause reset.
        audio = np.concatenate((np.full(60 * RATE, 0.25), np.zeros(RATE)))
        gaps, segments, counts, _ = replay(rec, audio, {**VARIANTS["shipped"], "endpoint": False}, 32)
        self.assertEqual(counts["pause_resets"], 1)
        self.assertEqual(gaps, [(0, segments[0][0], 0.6)])


if __name__ == "__main__":
    unittest.main()
