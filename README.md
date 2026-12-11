# Human or machine? Detecting AI-written science

A detector that tells human-written from AI-written scientific text. Each text
is a 50-word excerpt of a paper, or a machine imitation of one, with citations,
formulas, references and numbers masked as `[CITE]`, `[MATH]`, `[REF]` and
`[NUM]`.

Built for the shared task of the course Language and AI (JBC090), where it
scored **90.9%** on the hidden test set and finished **5th of 113**.

Case study: [thorvaldrovers.com/projects/language-ai](https://thorvaldrovers.com/projects/language-ai)

## Results

| System | Accuracy |
|---|---|
| Course baseline | 73.0% (hidden test) |
| Course reference system | 87.0% (hidden test) |
| **This detector** | **90.9% (hidden test)** |

Cross-validated accuracy of the parts, on the 1,602 training texts:

| Component | Accuracy |
|---|---|
| Word-count baseline | 74.3% |
| TF-IDF + style features | 85.6% |
| Frozen ELECTRA-small | 89.5% |
| Fine-tuned ELECTRA-base | 91.6% |
| Frozen ELECTRA-large | 92.1% |
| Combination | 93.2% |

## Constraints

Prediction had to run on **1 CPU, 2 GB of memory and 10 minutes** for about
900 texts, without internet. Training could use a GPU for up to an hour. Only
self-supervised pretrained models were allowed, and no data beyond the
training set.

## Project layout

```
train.py                  builds model/ from data/train.jsonl
predict.py                labels a JSONL file within the run limits
detector/
    model.py              component list, text model, stacking
    lm_features.py        transformer features, time guard, model loading
    style_features.py     hand-made style features
    quant.py              8-bit and 4-bit weight storage, low-memory loading
docs/case-study.md        write-up of the approach and results
```

## Usage

```
pip install -r requirements.txt
python train.py                               # GPU recommended, about 20 minutes
python predict.py input.jsonl output.jsonl    # 1 CPU is enough
```

`data/train.jsonl` holds one JSON object per line with `id`, `text` and
`label` (0 = human, 1 = machine). The course data is not included in this
repository. `input.jsonl` has `id` and `text`; `output.jsonl` gets `id` and
`label`.

## How it works

1. **Text model** (fallback only): logistic regression on TF-IDF word and
   character n-grams plus style features. Used only if no transformer
   component finishes in time.
2. **ELECTRA-base, fine-tuned** as a classifier (5 epochs, AdamW, learning
   rate 1e-4 with layer-wise decay 0.8).
3. **ELECTRA-small, frozen**: the mean hidden state of each layer, with a
   logistic regression on top.
4. **ELECTRA-large, frozen** (cascade): the same for all 24 layers.
5. **ELECTRA-base, second run** (cascade): another fine-tuning run with
   different seeds, averaged with the first.

A final logistic regression combines the components' log-odds. It is trained
on 5-fold out-of-fold predictions, once for every prefix of the component
list, so prediction can fall back to fewer components when time runs short.

**Cascade.** ELECTRA-large takes about 0.55 s per text on one CPU, too slow for
every text. It runs only on the 25% of texts whose score is closest to the
decision threshold, most uncertain first, while time allows. In
cross-validation this was as accurate as running it on every text.

**Memory.** Weights are stored as 8-bit (ELECTRA-small and -large) or 4-bit
(the fine-tuned models) integers. ELECTRA-large keeps its weights in 8 bits in
memory and de-quantizes one matrix at a time, which keeps the peak at about
1.1 GB instead of over 2 GB.

**Time.** Each component projects when it will finish; one that would end past
8 minutes is stopped and the system uses what has finished. An answer file is
written after each stage, so there is always output.

**Threshold.** The decision threshold moves towards the median score of the
input, by at most 0.5 on the log-odds scale. Texts from unseen AI models tend
to look more human to the model; this corrects part of that shift.

**Testing for unseen models.** Besides cross-validation, every change was
tested by holding out whole clusters of similar machine texts, as a stand-in
for AI models that are not in the training data.
