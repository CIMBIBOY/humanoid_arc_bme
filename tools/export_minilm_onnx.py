"""Download sentence-transformers/all-MiniLM-L6-v2 from Hugging Face and export model.onnx + vocab.txt for the on-robot intent classifier
(humanoid_arc_bme/onboard/command/embed_intent.py).

The ONNX model maps (input_ids, attention_mask, token_type_ids), all [batch, tokens] int64, to last_hidden_state [batch, tokens, 384]; the
mean pooling and the L2 normalisation are done by the classifier in numpy, as sentence-transformers does. Needs `transformers` and `torch`
(on the PC only, never on the robot). The robot needs onnxruntime and the two output files.

    python3 tools/export_minilm_onnx.py [--out ~/g1_models/minilm]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def export(out_dir: Path) -> None:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel

    out_dir.mkdir(parents=True, exist_ok=True)
    bert = AutoModel.from_pretrained(MODEL_ID).eval().requires_grad_(False)

    class Encoder(torch.nn.Module):   # fixed argument order and a single output, whatever the transformers version
        def forward(self, input_ids, attention_mask, token_type_ids):
            return bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state

    model = Encoder()
    example = torch.ones(1, 8, dtype=torch.long)
    axes = {name: {0: "batch", 1: "tokens"} for name in (*INPUTS, "last_hidden_state")}
    torch.onnx.export(model, (example, example, torch.zeros_like(example)), str(out_dir / "model.onnx"), input_names=list(INPUTS),
                      output_names=["last_hidden_state"], dynamic_axes=axes, opset_version=14, dynamo=False)
    shutil.copy(hf_hub_download(MODEL_ID, "vocab.txt"), out_dir / "vocab.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("~/g1_models/minilm").expanduser())
    export(ap.parse_args().out)
