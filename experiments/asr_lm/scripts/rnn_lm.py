"""Small LSTM language model and the stateful sherpa-onnx export wrapper."""

from __future__ import annotations

import torch
from torch import nn


class RnnLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        encoded = self.embedding(tokens)
        output, _ = self.rnn(encoded)
        return self.output(output)


class StatefulRnnLanguageModel(nn.Module):
    """ONNX interface expected by sherpa-onnx OnlineRnnLM shallow fusion."""

    def __init__(self, model: RnnLanguageModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, tokens: torch.Tensor, h0: torch.Tensor, c0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.model.embedding(tokens)
        output, (next_h, next_c) = self.model.rnn(encoded, (h0, c0))
        logits = self.model.output(output[:, -1, :])
        return torch.log_softmax(logits, dim=-1), next_h, next_c
