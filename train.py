"""Fine-tune a Swedish encoder to predict a grammaticality score in [0, 1].

The model is a standard AutoModelForSequenceClassification with one output logit. It is trained
with binary cross-entropy against the soft targets from build_dataset.py, so sigmoid(logit) is
directly the score (no clipping needed, unlike regression).

Usage:
    python train.py                                    # trains and saves to outputs/model
    python train.py --push_to_hub USER/swedish-grammaticality-modernbert
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

SEED = 0
BASE_MODEL = "AI-Sweden-Models/ModernBERT-base"
MAX_LENGTH = 256  # covers multi-sentence paragraphs; longer inputs are truncated
GOOD_THRESHOLD = 0.5  # target scores above this count as "good" for ROC-AUC


class SoftBCETrainer(Trainer):
    """Trainer whose loss is BCE-with-logits against float targets in [0, 1]."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").float()
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, targets = eval_pred
    scores = 1 / (1 + np.exp(-np.asarray(logits).reshape(-1)))
    targets = np.asarray(targets).reshape(-1)
    return {
        "spearman": spearmanr(targets, scores).correlation,
        "roc_auc": roc_auc_score(targets > GOOD_THRESHOLD, scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_model", default=BASE_MODEL)
    parser.add_argument("--data_dir", default="data/built")
    parser.add_argument("--output_dir", default="outputs/model")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_train_samples", type=int, default=None, help="for quick debugging runs")
    parser.add_argument("--push_to_hub", default=None, help="model repo id, e.g. USER/swedish-grammaticality-modernbert")
    args = parser.parse_args()
    set_seed(SEED)  # python, numpy and torch

    data = load_dataset("json", data_files={
        "train": f"{args.data_dir}/train.jsonl",
        "validation": f"{args.data_dir}/validation.jsonl",
    })
    if args.max_train_samples:
        data["train"] = data["train"].select(range(min(args.max_train_samples, len(data["train"]))))

    tok = AutoTokenizer.from_pretrained(args.base_model)
    data = data.map(
        lambda b: {**tok(b["text"], truncation=True, max_length=MAX_LENGTH), "labels": b["score"]},
        batched=True,
        remove_columns=data["train"].column_names,
    )
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1, reference_compile=False)

    use_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir="outputs/checkpoints",
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.06,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        group_by_length=True,  # batches of similar length -> far less padding, faster epochs
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="spearman",
        logging_steps=50,
        fp16=use_cuda and not torch.cuda.is_bf16_supported(),
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
        seed=SEED,
        data_seed=SEED,
        report_to="none",
    )
    trainer = SoftBCETrainer(
        model=model,
        args=training_args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print(json.dumps(metrics, indent=2))

    out = Path(args.output_dir)
    trainer.model.config.id2label = {0: "grammaticality"}
    trainer.model.config.label2id = {"grammaticality": 0}
    trainer.model.half().save_pretrained(out)  # fp16 weights: half the download and load time
    tok.save_pretrained(out)
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model to {out}")

    if args.push_to_hub:
        trainer.model.push_to_hub(args.push_to_hub)
        tok.push_to_hub(args.push_to_hub)
        print(f"Pushed to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
