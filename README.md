# Swedish grammaticality scorer

Scores Swedish text from 0 (ungrammatical) to 1 (grammatical) with a fine-tuned
[AI-Sweden-Models/ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base) (~150M parameters).

- **Model:** [`abodynasser22/swedish-grammaticality-modernbert`](https://huggingface.co/abodynasser22/swedish-grammaticality-modernbert)
- **Dataset:** [`abodynasser22/swedish-grammaticality`](https://huggingface.co/datasets/abodynasser22/swedish-grammaticality)
- **Paper:** [`paper/paper.md`](paper/paper.md)

## Predict

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

Input lines are `{"id": ..., "text": "..."}`, output lines `{"id": ..., "score": <float in [0, 1]>}`.
The model is downloaded from the Hub on first run. It uses a GPU in fp16 when available, otherwise CPU in fp32.

## Reproduce from scratch

```bash
pip install -r requirements.txt
python build_dataset.py      # downloads DaLAJ-GED + ScaLA-sv, writes data/built/{train,validation}.jsonl
python train.py              # fine-tunes ModernBERT-base, writes outputs/model
python evaluate.py           # runs predict.py on the starter test set (set MODEL_ID in predict.py to outputs/model to test the local copy)
```

Add `--push_to_hub USER/NAME` to `build_dataset.py` or `train.py` to publish. All randomness is seeded (`SEED = 0`),
and dependency versions are pinned. Exact bit-for-bit GPU reproducibility also depends on the GPU and CUDA version.
The reported model was trained on a Colab T4: [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) runs the whole
pipeline (build → train → publish → evaluate) with one click.

## How it works

| File | Role |
|---|---|
| `scoring.py` | Maps an example's number of errors to its training target in [0, 1]. |
| `build_dataset.py` | DaLAJ-GED learner sentences, ScaLA-sv corrupted sentences, synthetic multi-sentence paragraphs with 0–5 errors, word-salad negatives, and the starter train set. Removes any text in the starter test set and deduplicates. |
| `train.py` | One-logit sequence classifier trained with binary cross-entropy on the soft targets, so `sigmoid(logit)` is the score. The best checkpoint is picked by validation Spearman and saved in fp16. |
| `predict.py` | Length-sorted batching (minimal padding), fp16 on GPU, no `torch.compile` warm-up. |
| `evaluate.py` | The organisers' evaluator (Spearman, ROC-AUC, samples/min), pointed at `data/starter/`. |

## Data licences

DaLAJ-GED (Superlim 2, Språkbanken Text) and ScaLA (Alexandra Institute, CC BY-SA 4.0) keep their original licences.
The starter data comes from the assignment repository.
