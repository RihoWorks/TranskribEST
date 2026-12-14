from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import collections

from audit_corpus import read_ids, read_records
from build_lm_corpus_v2 import collect_documents, resolve_path, source_records
from piece_tokenizer import ApproximatePieceTokenizer, TokenTable
from prepare_corpus import normalize_for_vocab, split_sentences, vocabulary_characters
from score_ab import boundary_errors, edit_distance
from tokenizer_agreement import canonical


REPO_ROOT = Path(__file__).resolve().parents[3]
TOKENS = REPO_ROOT / "models" / "streaming-zipformer-et-en" / "tokens.txt"


class TokenizerTest(unittest.TestCase):
    def test_acoustic_vocabulary_excludes_disambiguation_symbols(self) -> None:
        table = TokenTable.load(TOKENS)

        self.assertEqual(table.vocab_size, 1117)
        self.assertEqual(table.acoustic_vocab_size, 1000)

    def test_estonian_text_round_trips(self) -> None:
        tokenizer = ApproximatePieceTokenizer(TokenTable.load(TOKENS))
        text = "kaks maja istungil riigisaladustele"

        token_ids = tokenizer.encode(text)

        self.assertNotIn(tokenizer.unk_id, token_ids)
        self.assertEqual(tokenizer.decode(token_ids), text)


class NormalizationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.table = TokenTable.load(TOKENS)
        self.vocabulary = vocabulary_characters(self.table)
        self.tokenizer = ApproximatePieceTokenizer(self.table)

    def test_semicolon_becomes_a_comma_the_model_can_emit(self) -> None:
        dropped: collections.Counter[str] = collections.Counter()
        self.assertNotIn(";", self.vocabulary)

        text = normalize_for_vocab("uudised; sport; ilm", self.vocabulary, dropped)

        self.assertEqual(text, "uudised, sport, ilm")
        self.assertEqual(dropped, collections.Counter())
        self.assertNotIn(self.tokenizer.unk_id, self.tokenizer.encode(text))

    def test_foreign_diacritics_fold_to_letters_the_model_learned(self) -> None:
        dropped: collections.Counter[str] = collections.Counter()

        text = normalize_for_vocab("Čapek ja Ābols", self.vocabulary, dropped)

        self.assertEqual(text, "Capek ja Abols")
        self.assertEqual(dropped, collections.Counter())

    def test_estonian_letters_are_never_folded(self) -> None:
        dropped: collections.Counter[str] = collections.Counter()

        text = normalize_for_vocab("kõneleja üksüheselt äärmine", self.vocabulary, dropped)

        self.assertEqual(text, "kõneleja üksüheselt äärmine")

    def test_what_cannot_be_represented_is_counted_not_hidden(self) -> None:
        dropped: collections.Counter[str] = collections.Counter()
        # The vocabulary genuinely has no digit seven - the acoustic model never emits one.
        self.assertNotIn("7", self.vocabulary)

        text = normalize_for_vocab("aastal 1997", self.vocabulary, dropped)

        self.assertEqual(text, "aastal 199")
        self.assertEqual(dropped["7"], 1)


class CorpusChunkingTest(unittest.TestCase):
    def test_dates_are_not_split_after_the_ordinal_day(self) -> None:
        text = "Registreeruda saab 1. detsembril. Teine lause."

        self.assertEqual(
            list(split_sentences(text)),
            ["Registreeruda saab 1. detsembril.", "Teine lause."],
        )

    def test_initials_are_not_split_as_sentence_boundaries(self) -> None:
        text = "Autor on R. Martin. Järgmine mõte."

        self.assertEqual(
            list(split_sentences(text)),
            ["Autor on R. Martin.", "Järgmine mõte."],
        )


class TokenizerAgreementTest(unittest.TestCase):
    def test_word_start_marker_is_compared_in_one_spelling(self) -> None:
        # sherpa hands back " kuus"; the token table writes "▁kuus". Without folding the
        # two together every word-initial piece scores as a disagreement, which measures
        # the API's formatting rather than the segmentation.
        self.assertEqual(canonical(" kuus"), "▁kuus")
        self.assertEqual(canonical(" "), "▁")
        self.assertEqual(canonical("st"), "st")
        self.assertEqual(canonical("▁ju"), "▁ju")


class ScoringTest(unittest.TestCase):
    def test_false_split_and_join_are_counted_separately(self) -> None:
        split, joined, comparable = boundary_errors(
            "kaks maja istungil".split(),
            "kaksmaja is tungil".split(),
        )

        self.assertEqual((split, joined), (1, 1))
        self.assertGreater(comparable, 0)

    def test_edit_distance(self) -> None:
        self.assertEqual(edit_distance("üks kaks kolm".split(), "üks kolm".split()), 1)


class CorpusAuditTest(unittest.TestCase):
    def test_directory_segments_are_grouped_by_episode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = root / "episode-one.jsonl"
            episode.write_text(
                "\n".join(
                    json.dumps({"content": text}, ensure_ascii=False)
                    for text in ("Esimene lause.", "Teine lause.")
                ),
                encoding="utf-8",
            )

            records = list(read_records(root, ("content",), group_files=True))

            self.assertEqual(records, [{"id": "episode-one", "text": "Esimene lause. Teine lause."}])
            self.assertEqual(read_ids(root, ("slug",)), {"episode-one"})


class LmV2CorpusTest(unittest.TestCase):
    def test_relative_paths_are_resolved_from_repo_root(self) -> None:
        self.assertEqual(
            resolve_path("models/streaming-zipformer-et-en/tokens.txt", REPO_ROOT),
            TOKENS,
        )

    def test_collect_documents_excludes_heldout_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text(
                "\n".join(
                    json.dumps(row, ensure_ascii=False)
                    for row in [
                        {"id": "keep", "text": "Üks korralik tekst."},
                        {"id": "drop", "text": "Seda ei tohi treeningusse panna."},
                        {"id": "dup", "text": "Üks korralik tekst."},
                    ]
                ),
                encoding="utf-8",
            )
            config = {
                "sources": [
                    {
                        "name": "unit",
                        "path": str(source),
                        "text_keys": ["text"],
                        "id_keys": ["id"],
                        "source_kind": "test",
                        "license_status": "test",
                    }
                ]
            }

            documents, report = collect_documents(config, REPO_ROOT, {"drop"})

            self.assertEqual([row["id"] for row in documents], ["unit:keep"])
            self.assertEqual(report["documents"], 1)
            self.assertEqual(report["excluded_heldout"], 1)
            self.assertEqual(report["excluded_duplicate"], 1)

    def test_single_text_file_is_a_document(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lecture.txt"
            path.write_text("Loengu tekst.", encoding="utf-8")

            self.assertEqual(
                list(source_records(path, ("text",), False)),
                [{"id": "lecture", "text": "Loengu tekst."}],
            )


if __name__ == "__main__":
    unittest.main()
