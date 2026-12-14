#!/usr/bin/env python3
"""Train a compact LSTM LM from prepare_corpus.py JSONL output."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from piece_tokenizer import TokenTable
from rnn_lm import RnnLanguageModel


class TokenDataset(Dataset[list[int]]):
    def __init__(self, path: Path):
        self.rows = [json.loads(line)["ids"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.rows:
            raise ValueError(f"No token rows in {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> list[int]:
        return self.rows[index]


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    table = TokenTable.load(args.tokens)
    sos_id = table.piece_to_id["<sos/eos>"]
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = RnnLanguageModel(
        table.acoustic_vocab_size,
        args.embedding_dim,
        args.hidden_size,
        args.num_layers,
        args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    train_loader = loader(args.train, args.batch_size, True, sos_id)
    valid_loader = loader(args.valid, args.batch_size, False, sos_id)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    print(f"device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device)
        valid_loss = run_epoch(model, valid_loader, None, device)
        print(
            f"epoch {epoch}: train nll {train_loss:.4f}, valid nll {valid_loss:.4f}, "
            f"valid ppl {math.exp(min(valid_loss, 20)):.2f}"
        )
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": {
                        "vocab_size": table.acoustic_vocab_size,
                        "embedding_dim": args.embedding_dim,
                        "hidden_size": args.hidden_size,
                        "num_layers": args.num_layers,
                        "dropout": args.dropout,
                        "sos_id": sos_id,
                    },
                },
                args.output_dir / "best.pt",
            )
    print(f"checkpoint: {args.output_dir / 'best.pt'}")
    return 0


def loader(path: Path, batch_size: int, shuffle: bool, sos_id: int) -> DataLoader:
    def collate(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = [torch.tensor([sos_id, *row], dtype=torch.long) for row in rows]
        targets = [torch.tensor([*row, sos_id], dtype=torch.long) for row in rows]
        return pad_sequence(inputs, batch_first=True, padding_value=0), pad_sequence(
            targets, batch_first=True, padding_value=0
        )

    return DataLoader(TokenDataset(path), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def run_epoch(model, batches, optimizer, device: torch.device) -> float:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    token_count = 0
    for inputs, targets in batches:
        inputs = inputs.to(device)
        targets = targets.to(device)
        with torch.set_grad_enabled(training):
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=0, reduction="sum")
            count = int((targets != 0).sum())
            normalized = loss / max(count, 1)
        if training:
            optimizer.zero_grad(set_to_none=True)
            normalized.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        loss_sum += float(loss.detach())
        token_count += count
    return loss_sum / max(token_count, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260826)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
