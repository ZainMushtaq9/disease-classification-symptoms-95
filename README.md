# Disease Classification from Symptom Descriptions

Classify a disease from a free-text symptom description, across 24 diseases, using TF-IDF text features — 1,153 symptom texts, 50 records per disease before deduplication.

## Results

| Model | Train accuracy | CV accuracy (5-fold) | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TF-IDF + Linear SVM | 1.0000 | 0.9750 | **0.9740** | 0.9765 | 0.9750 | 0.9747 |
| TF-IDF + Logistic Regression | 1.0000 | 0.9729 | 0.9654 | 0.9686 | 0.9667 | 0.9666 |
| TF-IDF + Random Forest | 1.0000 | 0.9447 | 0.9481 | 0.9528 | 0.9500 | 0.9496 |
| TF-IDF + Naive Bayes | 0.9957 | 0.9393 | 0.9177 | 0.9299 | 0.9208 | 0.9162 |
| TF-IDF + kNN (k=5) | 0.9675 | 0.8796 | 0.9048 | 0.9145 | 0.9083 | 0.9054 |

- Test set: **231 held-out symptom texts** (8–10 per disease), 225/231 correct for the Linear SVM.
- Majority-class baseline: **0.0417** — the classes are balanced, so accuracy is a fair headline here.
- Quality gate: CV and test accuracy agree within 0.003 for the best model; train–test gaps 0.026–0.078 across models.
- Final live demo in the notebook: **3/3 CORRECT** (peptic ulcer disease, urinary tract infection, Arthritis).

## The honest reading — read this before quoting the 0.9740

Fifteen of the 24 diseases reach F1 1.000, but the weakest — Psoriasis (F1 0.889), Dengue and peptic ulcer disease (0.900 each) — fail exactly where symptom vocabularies overlap: fever, pain and fatigue appear across many diseases. The texts are also short, template-style descriptions (12–55 words), so the model may not transfer to free-form patient writing with typos or negation. About one in eight test predictions scores below 0.50 confidence and would need a human in a triage flow. Full discussion in `REPORT.md`.

## Data

1,200 free-text symptom descriptions across 24 diseases (Psoriasis, Varicose Veins, Typhoid, Chicken pox, Impetigo, Dengue, Fungal infection, Common Cold, Pneumonia, Dimorphic Hemorrhoids, Arthritis, Acne, Bronchial Asthma, Hypertension, Migraine, Cervical spondylosis, Jaundice, Malaria, urinary tract infection, allergy, gastroesophageal reflux disease, drug reaction, peptic ulcer disease, diabetes), 50 records each. After removing 47 exact duplicate (label, text) pairs: 1,153 texts. Mean length 30.63 words / 171.11 characters. Missing values: 0. Vocabulary: 1,544 unique tokens (1,367 with English stopwords removed); the TF-IDF vocabulary fitted on the training split only has 1,262 terms. Shipped as the local file `Symptom2Disease.csv`.

The most common words are skin (365), lot (335), really (300), pain (293) and fever (230) — but the models key on disease-specific words: nails and peeling for Psoriasis, sinuses and sneezing for Common Cold, phlegm and mucous for Pneumonia.

![Words and characters per symptom text](figures/text-length-distributions.png)

![Most common words in symptom texts (top 15)](figures/most-common-words.png)

![Confusion matrix, TF-IDF + Linear SVM, test set (24 diseases)](figures/confusion-matrix.png)

![Per-disease F1 score, TF-IDF + Linear SVM](figures/per-disease-f1.png)

![Test accuracy by model](figures/model-comparison.png)

![Learning curve — TF-IDF + Linear SVM (accuracy)](figures/learning-curve.png)

## Files

- `31-disease-classification-symptoms-95-github.ipynb` — the full analysis, 31 code cells, executed with stored outputs (0 errors). Loads the local CSV, builds TF-IDF pipelines, trains five models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: text-length distributions, words by disease, most common words, confusion matrix, per-disease F1, learning curve, model comparison.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn and scikit-learn. Place `Symptom2Disease.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
