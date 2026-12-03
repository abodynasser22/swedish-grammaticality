"""How a text's known number of grammatical errors becomes a training target in [0, 1].

Every synthetic or corpus example we build knows how many errors it contains
(0 for a correct text). This single function decides what score the model is
taught to output for it, so it defines the model's whole scale.

Reference points from the organisers' starter data (data/starter/train.jsonl):
    0 errors -> mostly 0.95 (some 0.9-1.0)
    1 error  -> mostly 0.35-0.45
    2 errors -> mostly 0.20-0.25
    3 errors -> 0.05-0.15
"""


def error_count_to_score(n_errors: int, n_sentences: int = 1) -> float:
    """Return the training target for a text with `n_errors` errors spread over `n_sentences` sentences.

    Must return a float in [0, 1] and must be non-increasing in `n_errors`.
    """
     if n_errors <= 0:
        return 0.95
    scores = {1: 0.40, 2: 0.22}
    return scores.get(n_errors, 0.10)
