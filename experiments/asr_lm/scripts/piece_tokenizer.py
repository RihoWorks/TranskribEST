"""Tokenize text with the Zipformer token table when its SentencePiece model is absent.

The TalTech ONNX release contains tokens.txt but not the SentencePiece model used
during training. This adapter is intentionally isolated: replace it with the real
SentencePiece processor when the original model becomes available.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


SPECIAL_PIECES = {"<blk>", "<sos/eos>", "<unk>"}
DISAMBIG_PIECE = re.compile(r"#\d+")


@dataclass(frozen=True)
class TokenTable:
    piece_to_id: dict[str, int]
    id_to_piece: dict[int, str]

    @classmethod
    def load(cls, path: Path) -> "TokenTable":
        piece_to_id: dict[str, int] = {}
        id_to_piece: dict[int, str] = {}
        for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                piece, raw_id = raw.rsplit(maxsplit=1)
                token_id = int(raw_id)
            except ValueError as exc:
                raise ValueError(f"Malformed token row {path}:{line_number}: {raw!r}") from exc
            piece_to_id[piece] = token_id
            id_to_piece[token_id] = piece
        if piece_to_id.get("<blk>") != 0 or "<unk>" not in piece_to_id:
            raise ValueError(f"Unexpected token table: {path}")
        return cls(piece_to_id=piece_to_id, id_to_piece=id_to_piece)

    @property
    def vocab_size(self) -> int:
        return max(self.id_to_piece) + 1

    @property
    def acoustic_vocab_size(self) -> int:
        """Vocabulary emitted by the ASR joiner, before #0... disambiguation symbols."""
        disambig_ids = [
            token_id
            for piece, token_id in self.piece_to_id.items()
            if DISAMBIG_PIECE.fullmatch(piece)
        ]
        return min(disambig_ids, default=self.vocab_size)


class ApproximatePieceTokenizer:
    """Minimum-piece segmentation with token rank as a deterministic tie-break.

    SentencePiece BPE prefers merged pieces. Minimizing piece count reproduces that
    useful property; lower token ids break equal-length alternatives because this
    table is frequency-like. It is a pilot tokenizer, not a claim of bit-identical
    reconstruction of TalTech's unavailable tokenizer model.
    """

    def __init__(self, table: TokenTable):
        self.table = table
        self.unk_id = table.piece_to_id["<unk>"]
        self._pieces_by_first: dict[str, list[tuple[str, int]]] = {}
        for piece, token_id in table.piece_to_id.items():
            if piece in SPECIAL_PIECES or DISAMBIG_PIECE.fullmatch(piece) or not piece:
                continue
            self._pieces_by_first.setdefault(piece[0], []).append((piece, token_id))
        for pieces in self._pieces_by_first.values():
            pieces.sort(key=lambda item: (-len(item[0]), item[1]))

    def encode(self, text: str) -> list[int]:
        normalized = unicodedata.normalize("NFC", " ".join(text.split()))
        if not normalized:
            return []
        surface = "▁" + normalized.replace(" ", "▁")
        length = len(surface)
        # Keep only costs and one next pointer. Copying the complete token suffix
        # into every DP cell turns long transcripts quadratic in both time and
        # memory even though the segmentation problem itself is linear-ish.
        best: list[tuple[int, float] | None] = [None] * (length + 1)
        choice: list[tuple[int, int] | None] = [None] * length
        best[length] = (0, 0.0)
        for start in range(length - 1, -1, -1):
            for piece, token_id in self._pieces_by_first.get(surface[start], ()):
                end = start + len(piece)
                if end <= length and surface.startswith(piece, start) and best[end] is not None:
                    count, rank_cost = best[end]
                    candidate = (count + 1, rank_cost + math.log1p(token_id))
                    if best[start] is None or candidate < best[start]:
                        best[start] = candidate
                        choice[start] = (end, token_id)
            if best[start] is not None:
                continue
            # Unknown consumes one Unicode code point. This should be rare and is
            # reported by prepare_corpus.py rather than silently dropping text.
            count, rank_cost = best[start + 1]  # type: ignore[misc]
            best[start] = (count + 1, rank_cost + 100.0)
            choice[start] = (start + 1, self.unk_id)
        token_ids: list[int] = []
        position = 0
        while position < length:
            next_position, token_id = choice[position]  # type: ignore[misc]
            token_ids.append(token_id)
            position = next_position
        return token_ids

    def pieces(self, token_ids: list[int]) -> list[str]:
        return [self.table.id_to_piece.get(token_id, "<unk>") for token_id in token_ids]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.pieces(token_ids)).replace("▁", " ").strip()
