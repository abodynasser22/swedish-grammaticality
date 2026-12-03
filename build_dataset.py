"""Build the training and validation data and optionally publish them on the Hugging Face Hub.

Sources (all labelled with a number of errors, which scoring.py turns into a 0-1 target):
  1. DaLAJ-GED (Superlim 2): real sentences from Swedish learner essays, each either correct
     or containing exactly one error. Official train split -> train, dev split -> validation.
  2. ScaLA-sv: Universal Dependencies sentences, half corrupted by swapping or deleting a word.
  3. Synthetic paragraphs: 2-5 DaLAJ sentences joined together, each independently replaced by
     an erroneous version, so a paragraph carries 0..5 errors. Covers multi-sentence and
     multi-error inputs, which neither corpus has.
  4. Word salad: correct sentences with their words shuffled, treated as heavily broken text.
  5. The organisers' starter train set (train split only, scores used as given).

The starter *test* set is never used for training: any text that appears in it is removed.

Usage:
    python build_dataset.py                                  # writes data/built/{train,validation}.jsonl
    python build_dataset.py --push_to_hub USER/swedish-grammaticality
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

from scoring import error_count_to_score

SEED = 0
OUT_DIR = Path("data/built")
STARTER_TRAIN = Path("data/starter/train.jsonl")
STARTER_TEST = Path("data/starter/test.jsonl")


def normalise_label(value, names=None) -> int:
    """Return 1 if the example is incorrect, 0 if correct, whatever the source's label format."""
    if names is not None and isinstance(value, int):
        value = names[value]
    return int(str(value).strip().lower() in {"incorrect", "1", "false"})


def load_dalaj(split: str) -> list[dict]:
    ds = load_dataset("sprakbanken-se/superlim-2", "dalaj-ged-superlim", split=split)
    names = ds.features["label"].names
    return [{"text": r["sentence"].strip(), "n_errors": normalise_label(r["label"], names), "source": "dalaj"} for r in ds]


def load_scala() -> list[dict]:
    ds = load_dataset("alexandrainst/scala", data_files={"train": "sv/full_train-*.parquet"}, split="train")
    return [{"text": r["text"].strip(), "n_errors": normalise_label(r["label"]), "source": "scala"} for r in ds]


def make_paragraphs(sentences: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Join 2-5 random sentences. Each paragraph draws its own error rate so 0-error paragraphs are common."""
    correct = [s["text"] for s in sentences if s["n_errors"] == 0]
    wrong = [s["text"] for s in sentences if s["n_errors"] == 1]
    out = []
    for _ in range(n):
        k = rng.randint(2, 5)
        p_error = rng.choice([0.0, 0.0, 0.15, 0.3, 0.5])
        flags = [rng.random() < p_error for _ in range(k)]
        text = " ".join(rng.choice(wrong) if f else rng.choice(correct) for f in flags)
        out.append({"text": text, "n_errors": sum(flags), "n_sentences": k, "source": "paragraph"})
    return out


def make_word_salad(sentences: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Shuffle the words of correct sentences (keeping capitalisation and final punctuation plausible)."""
    pool = [s["text"] for s in sentences if s["n_errors"] == 0 and len(s["text"].split()) >= 6]
    out = []
    for text in rng.sample(pool, min(n, len(pool))):
        end = text[-1] if text[-1] in ".!?" else ""
        words = (text[:-1] if end else text).split()
        words[0] = words[0][0].lower() + words[0][1:] if not words[0].isupper() else words[0]
        rng.shuffle(words)
        shuffled = " ".join(words)
        out.append({"text": shuffled[0].upper() + shuffled[1:] + end, "n_errors": 3, "source": "word_salad"})
    return out


def load_starter_train() -> list[dict]:
    rows = [json.loads(line) for line in STARTER_TRAIN.open(encoding="utf-8")]
    return [{"text": r["text"], "score": r["score"], "source": "starter"} for r in rows]


def finalise(rows: list[dict], banned: set[str]) -> list[dict]:
    """Attach scores, drop texts that appear in the held-out starter test set, and deduplicate.

    A text seen with conflicting scores (e.g. a sentence that is correct in one corpus and
    flagged in another) is dropped entirely rather than resolved arbitrarily.
    """
    for r in rows:
        if "score" not in r:
            r["score"] = round(error_count_to_score(r["n_errors"], r.get("n_sentences", 1)), 4)
    scores_by_text: dict[str, set[float]] = {}
    for r in rows:
        scores_by_text.setdefault(r["text"], set()).add(r["score"])
    seen, out = set(), []
    for r in rows:
        t = r["text"]
        if not t or t in banned or t in seen or len(scores_by_text[t]) > 1:
            continue
        seen.add(t)
        out.append({"text": t, "score": r["score"], "n_errors": r.get("n_errors"), "source": r["source"]})
    return out


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": i, **r}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_paragraphs", type=int, default=12000)
    parser.add_argument("--n_word_salad", type=int, default=2000)
    parser.add_argument("--push_to_hub", default=None, help="dataset repo id, e.g. USER/swedish-grammaticality")
    args = parser.parse_args()
    rng = random.Random(SEED)

    banned = {json.loads(line)["text"] for line in STARTER_TEST.open(encoding="utf-8")}
    dalaj_train, dalaj_dev = load_dalaj("train"), load_dalaj("dev")

    train = (
        dalaj_train
        + load_scala()
        + make_paragraphs(dalaj_train, args.n_paragraphs, rng)
        + make_word_salad(dalaj_train, args.n_word_salad, rng)
        + load_starter_train()
    )
    validation = (
        dalaj_dev
        + make_paragraphs(dalaj_dev, args.n_paragraphs // 8, rng)
        + make_word_salad(dalaj_dev, args.n_word_salad // 8, rng)
    )
    train = finalise(train, banned)
    validation_texts_banned = banned | {r["text"] for r in train}  # no train/validation overlap
    validation = finalise(validation, validation_texts_banned)
    rng.shuffle(train)

    write_jsonl(train, OUT_DIR / "train.jsonl")
    write_jsonl(validation, OUT_DIR / "validation.jsonl")
    for name, rows in [("train", train), ("validation", validation)]:
        print(f"{name}: {len(rows)} examples | by source {dict(Counter(r['source'] for r in rows))}")
        print(f"  score distribution {sorted(Counter(r['score'] for r in rows).items())}")

    if args.push_to_hub:
        DatasetDict({
            "train": Dataset.from_json(str(OUT_DIR / "train.jsonl")),
            "validation": Dataset.from_json(str(OUT_DIR / "validation.jsonl")),
        }).push_to_hub(args.push_to_hub)
        print(f"Pushed to https://huggingface.co/datasets/{args.push_to_hub}")


if __name__ == "__main__":
    main()
