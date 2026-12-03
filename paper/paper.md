# Scoring Swedish Grammaticality with a Fine-Tuned ModernBERT

Abdalrahman Nasser · Selection task, AI Sweden master's thesis · December 2026

> Fill in every `[TODO]` from the Colab output (`notebooks/colab_run.ipynb`, steps 5–8) before sending.

## Approach

We fine-tune AI Sweden's ModernBERT-base (~150M parameters), an encoder pre-trained on Scandinavian text, to output one logit. The training loss is binary cross-entropy against soft targets in [0, 1], so `sigmoid(logit)` is the grammaticality score and needs no clipping. We chose a fine-tuned encoder over three alternatives. Prompting a decoder under 1.3B parameters is slower per sample and weaker at fine-grained Swedish grammar. Frozen embeddings with a regressor (the starter baseline) mean-pool away the token-level signal that an agreement or word-order error leaves. The *base* model rather than *large* trades a little accuracy for roughly 2–3× throughput, and throughput is part of the evaluation. Inference sorts texts by length to minimise padding and runs in fp16 on GPU.

## Data

Training data is published as `abodynasser22/swedish-grammaticality`. Every example carries a number of errors *n*, which a fixed function maps to a target score. It is calibrated on the starter data: *n* = 0 → [TODO], 1 → [TODO], 2 → [TODO], 3+ → [TODO]. Sources:

1. **DaLAJ-GED** (Superlim 2): sentences from Swedish learner essays (SweLL), each correct or containing exactly one real learner error. These include wrong gender and agreement, verb forms, prepositions, word order and split compounds. Its train split goes to training and its dev split to validation.
2. **ScaLA-sv**: Universal Dependencies sentences, half of them corrupted by swapping adjacent words or deleting a word.
3. **Synthetic paragraphs**: 2–5 DaLAJ sentences joined together, each independently swapped for an erroneous version. This gives multi-sentence texts with exactly known error counts (0–5), which the test examples contain but neither corpus has.
4. **Word salad**: correct sentences with shuffled words, labelled as heavily broken text.
5. **Starter train set**: 478 examples, with scores used as given.

Every text in the starter test set is removed, as are texts that would overlap between train and validation. Texts that occur with conflicting labels are dropped. Final sizes: [TODO] train and [TODO] validation examples.

## Experiments

We train for 2 epochs (lr 3e-5, batch size 32, max length 256, linear warm-up and decay), evaluate every 500 steps and keep the checkpoint with the best validation Spearman. Seeds are fixed and dependencies pinned. Evaluation uses the organisers' `evaluate.py` on the 120-example starter test set (Spearman, ROC-AUC, samples per minute including model loading), plus our validation set. [TODO: describe anything else you tried and what did not work, e.g. regression (MSE) vs BCE targets, ModernBERT-large, training without synthetic paragraphs.]

## Results

| System | Hardware | Spearman | ROC-AUC | Samples/min |
|---|---|---|---|---|
| Starter baseline (frozen ModernBERT-large + SVR) | laptop CPU (organisers) | 0.528 | 0.783 | 714 |
| Ours | Colab T4 GPU | [TODO] | [TODO] | [TODO] |
| Ours | Colab CPU ([TODO] cores) | [TODO] | [TODO] | [TODO] |

Validation set: Spearman [TODO], ROC-AUC [TODO]. On a test set of 120 texts, model loading dominates the measured time, so throughput on a large test set will be considerably higher.

## Limitations

- **Errors outside the training distribution.** DaLAJ covers learner errors and ScaLA covers word swaps and deletions. Fluent but semantically incoherent machine-generated text (like the assignment's "I norröna tid fanns det svält…" example) has few such surface errors and may score too high. [TODO: example + score]
- **Scale compression for long texts.** Targets depend on the error count, not the error density. One error in a five-sentence paragraph gets the same target as in a single sentence, and the model can misjudge long, mostly correct texts. [TODO: example + score]
- **Spelling vs grammar.** DaLAJ includes some orthographic errors, so the model also penalises typos, which a strictly grammatical scorer would not.
- **Label granularity.** The model learns the step-wise mapping from error counts. It cannot distinguish a severe error from a minor one with the same count. [TODO: example from step 8 of the notebook]
- **Truncation.** Texts longer than 256 tokens are truncated, so errors near the end of long texts go unseen.

## References

- Volodina et al. (2023). DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish. Superlim 2, Språkbanken Text.
- Nielsen (2023). ScandEval: A Benchmark for Scandinavian Natural Language Processing. NoDaLiDa.
- Warner et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT).
- AI Sweden (2025). AI-Sweden-Models/ModernBERT-base, Hugging Face model card.
