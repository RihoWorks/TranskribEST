#!/usr/bin/env python3
"""Turn text/JSON/JSONL sources into tokenized train and validation JSONL files."""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable

from piece_tokenizer import DISAMBIG_PIECE, SPECIAL_PIECES, ApproximatePieceTokenizer, TokenTable


TEXT_SUFFIXES = {".txt", ".json", ".jsonl"}
DEFAULT_TEXT_KEYS = ("content", "text", "transcript", "sentence")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
DIGIT = re.compile(r"\d")
ORDINAL_OR_INITIAL = re.compile(r"(?:^|\s)(?:\d+|[A-ZÕÄÖÜŠŽ])\.$")

# Characters the acoustic vocabulary cannot represent, mapped to the nearest thing it
# can. Anything the model never emitted during its own training is absent here, so a
# corpus written for human readers carries marks the tokenizer can only answer with
# <unk> - and an <unk> is not a hard error, it is a token the LM cannot score at all.
#
# `;` is the whole story on the synopsis corpus: 3,404 of 3,525 unknown characters,
# 97% of them. ERR's metadata uses it to separate list items. Nobody says it, and the
# comma is what the model does emit at that boundary.
VOCAB_SUBSTITUTIONS = {
    ";": ",",
    "´": "'",
    "`": "'",
    "‘": "’",
    "“": "„",
    "”": "„",
}


def main() -> int:
    args = parse_args()
    table = TokenTable.load(args.tokens)
    tokenizer = ApproximatePieceTokenizer(table)
    vocabulary = vocabulary_characters(table)
    dropped: collections.Counter[str] = collections.Counter()
    number_stats: collections.Counter[str] = collections.Counter()
    number_verbalizer = load_number_verbalizer(args.verbalize_numbers)
    files = discover(args.input)
    if not files:
        raise SystemExit("No input text files found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        "train": (args.output_dir / "train.jsonl").open("w", encoding="utf-8", newline="\n"),
        "valid": (args.output_dir / "valid.jsonl").open("w", encoding="utf-8", newline="\n"),
    }
    counts = {"train": 0, "valid": 0, "tokens": 0, "unk": 0}
    try:
        for source in files:
            documents = read_documents(source, tuple(args.text_key), args.record_documents)
            for document_key, raw_text in documents:
                text = maybe_verbalize_numbers(raw_text, number_verbalizer, number_stats)
                text = normalize_for_vocab(text, vocabulary, dropped)
                split = split_for(document_key, args.validation_percent)
                for sentence in sentence_chunks(text, args.max_tokens, tokenizer):
                    token_ids = tokenizer.encode(sentence)
                    if not token_ids:
                        continue
                    row = {"source": document_key, "text": sentence, "ids": token_ids}
                    handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[split] += 1
                    counts["tokens"] += len(token_ids)
                    counts["unk"] += token_ids.count(tokenizer.unk_id)
    finally:
        for handle in handles.values():
            handle.close()

    unknown_share = 100 * counts["unk"] / counts["tokens"] if counts["tokens"] else 0.0
    print(f"sources: {len(files)}")
    print(f"samples: {counts['train']} train, {counts['valid']} valid")
    print(f"tokens:  {counts['tokens']} ({counts['unk']} unknown, {unknown_share:.2f}%)")
    if dropped:
        summary = ", ".join(
            f"U+{ord(character):04X} {character!r} x{count}"
            for character, count in dropped.most_common(10)
        )
        print(f"dropped: {sum(dropped.values())} characters outside the vocabulary: {summary}")
    if args.verbalize_numbers:
        digit_documents = number_stats["documents_with_digits"]
        converted = number_stats["converted_spans"]
        failed = number_stats["failed_spans"]
        clean = number_stats["documents_cleaned"]
        print(
            "numbers: "
            f"{digit_documents} digit documents, "
            f"{converted} spans verbalized, {failed} left written, "
            f"{clean} documents cleaned"
        )
    print(f"output:  {args.output_dir}")
    return 0


def vocabulary_characters(table: TokenTable) -> set[str]:
    """Every character the acoustic pieces are built from, so `▁` included."""
    characters: set[str] = set()
    for piece in table.piece_to_id:
        if piece in SPECIAL_PIECES or DISAMBIG_PIECE.fullmatch(piece):
            continue
        characters.update(piece)
    return characters


def normalize_for_vocab(
    text: str, vocabulary: set[str], dropped: collections.Counter[str]
) -> str:
    """Rewrite what the vocabulary cannot hold, and count what still will not fit.

    Two steps, in order. Substitution first, for marks that have a real equivalent the
    model does emit. Then diacritic folding: a foreign name's `č` decomposes to `c` plus
    a combining caron, and where the base letter IS in the vocabulary that is exactly
    what the recognizer would have produced anyway - it never learned the accent.

    Whatever survives both is counted rather than silently dropped. The count is the
    point: it is how the semicolon was found, and it is how the next one will be.
    """
    substituted = "".join(VOCAB_SUBSTITUTIONS.get(character, character) for character in text)
    result: list[str] = []
    for character in substituted:
        if character in vocabulary or character.isspace():
            result.append(character)
            continue
        folded = "".join(
            part
            for part in unicodedata.normalize("NFD", character)
            if not unicodedata.combining(part)
        )
        if folded and all(part in vocabulary for part in folded):
            result.append(folded)
            continue
        dropped[character] += 1
    return unicodedata.normalize("NFC", "".join(result))


def load_number_verbalizer(enabled: bool) -> Callable[[str], tuple[str, int, int]] | None:
    if not enabled:
        return None
    try:
        from verbalize_numbers import build_verbalizer, verbalize_spans
    except ModuleNotFoundError as exc:
        missing = exc.name or "pynini/words2numbers"
        raise SystemExit(
            "--verbalize-numbers needs pynini and kiirkirjutaja words2numbers.py. "
            "Run prepare_corpus.py inside the et-numbers Docker image described in "
            f"docs/ASR_SHALLOW_FUSION.md. Missing module: {missing}"
        ) from exc

    fst = build_verbalizer()
    return lambda text: verbalize_spans(fst, text)


def maybe_verbalize_numbers(
    text: str,
    verbalizer: Callable[[str], tuple[str, int, int]] | None,
    stats: collections.Counter[str],
) -> str:
    if verbalizer is None or not DIGIT.search(text):
        return text
    stats["documents_with_digits"] += 1
    rewritten, converted, failed = verbalizer(text)
    stats["converted_spans"] += converted
    stats["failed_spans"] += failed
    if not DIGIT.search(rewritten):
        stats["documents_cleaned"] += 1
    return rewritten


def discover(patterns: list[str]) -> list[Path]:
    found: set[Path] = set()
    for pattern in patterns:
        matches = [Path(value) for value in glob.glob(pattern, recursive=True)]
        if not matches and Path(pattern).exists():
            matches = [Path(pattern)]
        for match in matches:
            if match.is_dir():
                found.update(path for path in match.rglob("*") if path.suffix.lower() in TEXT_SUFFIXES)
            elif match.suffix.lower() in TEXT_SUFFIXES:
                found.add(match)
    return sorted(path.resolve() for path in found)


def read_texts(path: Path, keys: tuple[str, ...]) -> Iterable[str]:
    if path.suffix.lower() == ".txt":
        yield path.read_text(encoding="utf-8")
        return
    raw = path.read_text(encoding="utf-8-sig")
    values: list[Any]
    if path.suffix.lower() == ".jsonl":
        values = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        values = parsed if isinstance(parsed, list) else [parsed]
    for value in values:
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key in keys:
                text = value.get(key)
                if isinstance(text, str) and text.strip():
                    yield text
                    break


def read_documents(path: Path, keys: tuple[str, ...], records_are_documents: bool) -> Iterable[tuple[str, str]]:
    if not records_are_documents or path.suffix.lower() == ".txt":
        yield str(path), " ".join(read_texts(path, keys))
        return
    raw = path.read_text(encoding="utf-8-sig")
    values = (
        [json.loads(line) for line in raw.splitlines() if line.strip()]
        if path.suffix.lower() == ".jsonl"
        else json.loads(raw)
    )
    if not isinstance(values, list):
        values = [values]
    for index, value in enumerate(values):
        texts = list(texts_from_value(value, keys))
        if texts:
            identity = None
            if isinstance(value, dict):
                identity = value.get("show_id") or value.get("slug") or value.get("id")
            yield f"{path}#{identity or index}", " ".join(texts)


def texts_from_value(value: Any, keys: tuple[str, ...]) -> Iterable[str]:
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, dict):
        for key in keys:
            text = value.get(key)
            if isinstance(text, str) and text.strip():
                yield text
                return


def sentence_chunks(
    text: str, max_tokens: int, tokenizer: ApproximatePieceTokenizer
) -> Iterable[str]:
    normalized = " ".join(text.split())
    for sentence in split_sentences(normalized):
        words = sentence.split()
        current: list[str] = []
        current_tokens = 0
        for word in words:
            word_tokens = len(tokenizer.encode(word))
            if current and current_tokens + word_tokens > max_tokens:
                yield " ".join(current)
                current = [word]
                current_tokens = word_tokens
            else:
                current.append(word)
                current_tokens += word_tokens
        if current:
            yield " ".join(current)


def split_sentences(text: str) -> Iterable[str]:
    """Split on sentence punctuation, but keep dates and initials together."""
    start = 0
    for match in SENTENCE_BREAK.finditer(text):
        prefix = text[start : match.start()]
        if ORDINAL_OR_INITIAL.search(prefix):
            continue
        sentence = prefix.strip()
        if sentence:
            yield sentence
        start = match.end()
    tail = text[start:].strip()
    if tail:
        yield tail


def split_for(document_key: str, validation_percent: int) -> str:
    bucket = int.from_bytes(hashlib.sha256(document_key.encode("utf-8")).digest()[:4], "big") % 100
    return "valid" if bucket < validation_percent else "train"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="File, directory, or glob; repeatable")
    parser.add_argument("--tokens", type=Path, required=True, help="Zipformer tokens.txt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--text-key", action="append", default=list(DEFAULT_TEXT_KEYS))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument(
        "--record-documents",
        action="store_true",
        help="Treat each JSON/JSONL record as a separate document (for episode manifests)",
    )
    parser.add_argument(
        "--verbalize-numbers",
        action="store_true",
        help="Rewrite standalone written numbers to spoken Estonian before tokenization",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
