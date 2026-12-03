# Scoring Swedish Grammaticality with a Fine-Tuned ModernBERT

Abdalrahman Nasser · Selection task, AI Sweden master's thesis · December 2026

Code: github.com/abodynasser22/swedish-grammaticality · Model: abodynasser22/swedish-grammaticality-modernbert · Data: abodynasser22/swedish-grammaticality

## Approach

We fine-tune AI Sweden's ModernBERT-base (150M parameters), an encoder pre-trained on Scandinavian text, to output a single logit. The training loss is binary cross-entropy against soft targets in [0, 1], so `sigmoid(logit)` is the grammaticality score and needs no clipping. We chose a fine-tuned encoder over three alternatives:

- **Prompting a decoder** under the 1.3B limit is slower per text and less reliable on fine-grained Swedish grammar.
- **Frozen embeddings with a regressor** (the starter baseline) average away the token-level signal that a single agreement or word-order error leaves.
- **ModernBERT-large** has roughly 2.5× more parameters than *base*. Since throughput is part of the evaluation, we preferred *base*.

At inference, texts are sorted by length so each batch carries little padding. The model runs in fp16 on GPU, and its weights are stored in fp16 (300 MB) to shorten download and loading time.

## Data

The training data is published as `abodynasser22/swedish-grammaticality`. Every example has a known number of errors *n*, which a fixed function turns into a target. The function is calibrated on the organisers' starter labels: *n* = 0 → 0.95, 1 → 0.40, 2 → 0.22, 3 or more → 0.10. Errors are counted per text, not per sentence, because the starter data gives a one-error paragraph the same score as a one-error sentence. Sources:

1. **DaLAJ-GED** (Superlim 2): 35,462 sentences from Swedish learner essays (SweLL). Each is either correct or contains exactly one real learner error, such as wrong agreement, verb form, preposition, word order or a split compound. Its train split is used for training and its dev split for validation.
2. **ScaLA-sv**: 7,434 Universal Dependencies sentences, half of them corrupted by swapping adjacent words or deleting a word.
3. **Synthetic paragraphs** (12,000): 2–5 DaLAJ sentences joined together, with each sentence independently swapped for an erroneous version. This gives multi-sentence texts with exactly known error counts (0–5), which the test examples contain but neither corpus does.
4. **Word salad** (2,000): correct sentences with their words shuffled, labelled as heavily broken text (*n* = 3).
5. **Starter train set** (477 after deduplication): scores used as given.

Every text in the starter test set is removed, as are texts that would overlap between train and validation. Texts that appear with conflicting labels are dropped. The final sets have **57,373 training** and **6,432 validation** examples. Validation is built from DaLAJ dev only, as sentences, paragraphs and word salad.

## Experiments

We train for 2 epochs (3,586 steps; learning rate 3e-5; batch size 32; max length 256; linear warm-up and decay). The model is evaluated every 500 steps, and the checkpoint with the best validation Spearman is kept. Seeds are fixed and dependency versions pinned, and the full pipeline runs from one Colab notebook. Training took 41 minutes on a Colab T4.

Validation Spearman rose steadily, from 0.660 at step 500 to 0.702 at step 1,500, 0.746 at step 2,500 and 0.760 at step 3,500 (ROC-AUC from 0.875 to 0.924). It had not clearly plateaued, so a third epoch might still help.

Because of the time budget we trained a single configuration and ran no ablations. The next experiments would be:

- MSE regression versus soft-target BCE
- ModernBERT-large versus base
- training without the synthetic paragraphs
- synthetic corruptions for the error types the model misses (prepositions, verb forms; see Limitations)

Test evaluation uses the organisers' `evaluate.py` on the 120-text starter test set. It reports Spearman, ROC-AUC and samples per minute, with model loading included in the time.

## Results

| System | Hardware | Spearman | ROC-AUC | Time (s) | Samples/min |
|---|---|---|---|---|---|
| Starter baseline (frozen ModernBERT-large + SVR) | laptop CPU (organisers) | 0.528 | 0.783 | 10.1 | 714 |
| Ours | Colab T4 GPU | **0.788** | **0.933** | 18.9 | 381 |
| Ours | Colab CPU (Intel Xeon @ 2.00 GHz) | 0.789 | 0.934 | 27.9 | 258 |

On our validation set the model reaches Spearman 0.760 and ROC-AUC 0.924. The GPU figure uses the model downloaded from the Hub and already cached; the first run, including the 300 MB download, took 28.3 s. With only 120 texts, start-up (Python imports, loading weights) dominates the time, so the samples-per-minute figure understates throughput on a larger test set. The baseline was measured on different hardware and its time is not directly comparable.

## Limitations

The model's largest errors on the starter test set show a clear pattern. **11 of the 12 largest errors are erroneous sentences scored as correct**: short sentences containing one subtle error got scores of 0.89–0.95 instead of about 0.4. Examples:

- **Verb and participle forms:** *Vem ägar den här cykeln?* (äger), scored 0.92. *Ringa mig när du är framme* (Ring), 0.93. *licensjakt är tillåtit* (tillåten), 0.92. *Uppsatsen ska vara inlämnat* (inlämnad), 0.94.
- **Prepositions and idioms:** *Hon har ont på huvudet* (i huvudet), 0.94. *Vi ses i måndag* (på måndag), 0.91. *Butiken stänger på sex* (klockan sex), 0.89.
- **Definiteness and comparison:** *den enorma målning* (målningen), 0.95. *mer korta* (kortare), 0.93.
- **Missing subject or reflexive:** *Gör ont* (Det gör ont), 0.90. *vi bestämde att stanna* (bestämde oss för att), 0.94.

These are single, local errors in otherwise fluent sentences, and the model's scores for them stay high. The one false negative is a correct sentence in a technical register, *Servern startades om under natten, och tjänsten fungerar nu som vanligt.*, which scored 0.53. This suggests that unfamiliar vocabulary or style is sometimes mistaken for an error.

Further limitations:

- **Fluent but incoherent text.** The training data has learner errors and word swaps, but no fluent, semantically incoherent text, such as the assignment's machine-generated "I norröna tid fanns det svält…" example. We expect such text to score too high, but we did not test it.
- **Error count, not density.** Targets depend on how many errors a text has, not how dense they are, so one error in a long paragraph is penalised as much as one in a short sentence.
- **Coarse labels.** The model cannot tell a severe error from a minor one when both texts have the same error count.
- **Truncation.** Texts longer than 256 tokens are truncated, so errors near the end of long texts are not seen.

## References

- Volodina, E. et al. (2023). DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish. Superlim 2, Språkbanken Text.
- Nielsen, D. (2023). ScandEval: A Benchmark for Scandinavian Natural Language Processing. NoDaLiDa 2023.
- Warner, B. et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference. arXiv:2412.13663.
- AI Sweden (2025). AI-Sweden-Models/ModernBERT-base. Hugging Face model card.
