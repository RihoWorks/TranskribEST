#!/usr/bin/env python3
"""Export a trained checkpoint to sherpa-onnx's stateful OnlineRnnLM format."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from rnn_lm import RnnLanguageModel, StatefulRnnLanguageModel


def main() -> int:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = RnnLanguageModel(
        config["vocab_size"],
        config["embedding_dim"],
        config["hidden_size"],
        config["num_layers"],
        config["dropout"],
    )
    model.load_state_dict(checkpoint["model"])
    wrapper = StatefulRnnLanguageModel(model.eval()).eval()
    tokens = torch.tensor([[config["sos_id"]]], dtype=torch.int64)
    state_shape = (config["num_layers"], 1, config["hidden_size"])
    h0 = torch.zeros(state_shape, dtype=torch.float32)
    c0 = torch.zeros(state_shape, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (tokens, h0, c0),
        args.output,
        opset_version=17,
        input_names=["x", "h0", "c0"],
        output_names=["log_probs", "next_h0", "next_c0"],
        external_data=False,
        dynamic_axes={
            "x": {0: "N", 1: "L"},
            "h0": {1: "N"},
            "c0": {1: "N"},
            "log_probs": {0: "N"},
            "next_h0": {1: "N"},
            "next_c0": {1: "N"},
        },
    )
    exported = onnx.load(args.output)
    for key, value in {
        "model_type": "rnn_lm",
        "version": "1",
        "num_layers": config["num_layers"],
        "hidden_size": config["hidden_size"],
        "sos_id": config["sos_id"],
        "vocab_size": config["vocab_size"],
    }.items():
        prop = exported.metadata_props.add()
        prop.key = key
        prop.value = str(value)
    onnx.checker.check_model(exported)
    onnx.save(exported, args.output)
    print(f"exported: {args.output} ({args.output.stat().st_size / 1024 / 1024:.1f} MiB)")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
