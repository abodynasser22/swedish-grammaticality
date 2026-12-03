"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": float}.
"""

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "abodynasser22/swedish-grammaticality-modernbert"  # Hugging Face Hub id (or a local path)
MAX_LENGTH = 256  # must match train.py
BATCH_SIZE = 64


def load(model_id: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # fp16 on GPU; on CPU fp16 matmuls are slow, so upcast to fp32.
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    # reference_compile=False: skip ModernBERT's torch.compile, whose warm-up would cost more than it saves here.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, torch_dtype=dtype, reference_compile=False
    ).to(device).eval()
    return tok, model, device


@torch.inference_mode()
def score(texts: list[str], tok, model, device: str, batch_size: int = BATCH_SIZE) -> list[float]:
    """Return one score per text, in input order.

    Texts are processed shortest-first so each batch is padded only to its own longest text,
    which removes most of the wasted computation on padding tokens.
    """
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        logits = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).logits
        for i, s in zip(idx, torch.sigmoid(logits.float().squeeze(-1)).tolist()):
            scores[i] = s
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=MODEL_ID, help="Hub id or local directory of the fine-tuned model")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    tok, model, device = load(args.model)
    scores = score([r["text"] for r in rows], tok, model, device, args.batch_size)

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
