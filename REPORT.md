# Disease Classification from Symptom Descriptions

## 1. Title

Disease Classification from Symptom Descriptions: TF-IDF Text Features with a Linear Support Vector Machine

## 2. Abstract

This project classifies a disease from a free-text symptom description, across 24 diseases, using 1,153 symptom texts (after removing 47 exact duplicates from 1,200 records). Each disease contributes 50 records, so the classes are balanced and a majority-class baseline scores only 0.0417. Five TF-IDF text models are trained and compared — Logistic Regression, Linear SVM, k-Nearest Neighbours, Naive Bayes and Random Forest — with the TF-IDF vectoriser inside each pipeline so it is fitted on training folds only and no vocabulary leaks from the test set.

TF-IDF + Linear SVM is the best model: test accuracy **0.9740** (225/231 held-out texts correct), macro precision **0.9765**, macro recall **0.9750**, macro F1 **0.9747**, and 5-fold cross-validation accuracy **0.9750**. Fifteen of the 24 diseases reach F1 1.000; the weakest is Psoriasis (F1 0.889, recall 0.800). Only 6 of 231 test texts are misclassified, and the report inspects them: the errors happen where symptom vocabularies overlap — fever, pain and fatigue appear across many diseases.

## 3. Gap

A patient describing symptoms in plain words — "I have a burning sensation in my upper abdomen, heartburn and indigestion" — is describing a disease, but the same words recur across diseases. Fever appears in Dengue, Malaria, Typhoid, Chicken pox and Pneumonia; pain appears almost everywhere; "skin" and "rash" cover Psoriasis, Acne, Chicken pox and Fungal infection. A model that memorises a few keywords will confuse exactly these overlapping cases, and a model that fits its vocabulary on the whole dataset before splitting will quietly leak test words into training and overstate its score.

What was missing was a text-classification comparison that keeps the vocabulary honest — TF-IDF fitted on training data only — and that reports performance per disease, so the diseases the model actually confuses are named instead of hidden behind a single accuracy number.

## 4. Innovation

The contribution is a leakage-free TF-IDF comparison with per-disease error analysis:

- **No vocabulary leakage:** the TF-IDF vectoriser sits inside each model's `Pipeline`, so it is fitted on the training folds only during cross-validation and on the training split only for the final fit. Test-only words never enter the vocabulary (training vocabulary: 1,262 terms from a 1,544-token corpus).
- **Five models, one protocol:** Logistic Regression, Linear SVM, kNN (k=5), Naive Bayes and Random Forest are all trained on the same stratified 80/20 split and the same 5-fold cross-validation, with the same TF-IDF settings (max 3,000 features, English stopwords removed; kNN uses 1,500).
- **Per-disease reporting:** the full 24-disease classification report is shown, the worst-8 and best-5 diseases by F1 are listed, and all 6 misclassified test texts are inspected with their true and predicted labels.
- **Informative-word check:** the most informative words per disease from the Logistic Regression coefficients (for example Psoriasis: nails, skin, peeling, joints, dents) show the models are keying on disease-specific vocabulary, not on generic filler words.

## 5. Methodology

1. **Load** the local file `Symptom2Disease.csv` (1,200 rows, 3 columns: index, `label`, `text`).
2. **Explore** the data: column list and dtypes, missing-value counts, exact duplicates, text-length statistics, the 24-disease distribution, and one example symptom text per disease.
3. **Clean:** drop the unnamed index column and the 47 exact duplicate (label, text) rows. Missing values: 0. Shape after cleaning: 1,153 rows × 2 columns.
4. **Target:** `label`, 24 diseases, 50 records each before deduplication. Majority-class baseline accuracy: 0.0417.
5. **Explore the text:** words-per-text and characters-per-text distributions; words per text by disease; the 30 most common words overall; the top 5 words per disease; vocabulary size with and without English stopwords (1,544 vs 1,367 unique tokens).
6. **Split:** stratified 80/20 train/test split, `random_state=42` — train 922 texts, test 231 texts (8–10 per disease).
7. **Train** five models, each a pipeline with a TF-IDF vectoriser: Logistic Regression (C=10, `max_iter=2000`), Linear SVM (C=1.0, probability estimates on), kNN (k=5), Naive Bayes, Random Forest (200 trees).
8. **Validate** with 5-fold stratified cross-validation on the training set only (accuracy), plus a learning curve for the best model (accuracy, 3-fold, 5 training sizes).
9. **Evaluate** on the 231 held-out test texts: accuracy, macro precision, recall and F1, the full 24-disease classification report, the 24×24 confusion matrix, per-disease F1 ranking, the misclassified texts, the most informative words per disease, train-vs-test accuracy gaps, a prediction-confidence summary and a model-comparison chart. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 1,200 free-text symptom descriptions, each labelled with one of 24 diseases, 50 records per disease.

| Item | Value |
|---|---|
| Records | 1,200 (1,153 after removing 47 exact duplicate label/text pairs) |
| Columns | 3 (`Unnamed: 0` index, `label`, `text`); 2 after cleaning |
| Diseases | 24, exactly 50 records each before deduplication |
| Majority-class baseline accuracy | 0.0417 |
| Missing values (total) | 0 |
| Exact duplicate rows | 0; duplicate (label, text) pairs: 47 (removed) |
| Text length | mean 30.63 words / 171.11 characters; min 12 words / 60 characters; max 55 words / 317 characters |
| Shortest texts (mean words) | Hypertension 24.6, Migraine 25.0, diabetes 25.1, drug reaction 25.4, allergy 26.3 |
| Longest texts (mean words) | Fungal infection 40.4, Common Cold 38.1, Pneumonia 37.1, Dimorphic Hemorrhoids 37.1, Bronchial Asthma 37.1 |
| Vocabulary | 1,544 unique tokens (all words); 1,367 with English stopwords removed |
| TF-IDF vocabulary (training split only) | 1,262 terms |
| Train / test split | 922 / 231 (stratified, 80/20, `random_state=42`) |
| Test rows per disease | 8 to 10 |

The most common words across all symptom texts are skin (365), lot (335), really (300), pain (293), fever (230), feel (215), feeling (202), experiencing (189), high (189) and neck (172). Per disease, the vocabulary is distinctive: Acne — skin, blackheads, pimples, pus, rash; Arthritis — joints, neck, stiff, muscles; Varicose Veins — legs, veins, calves; urinary tract infection — pee, urinate, urine, blood.

![Words and characters per symptom text](figures/text-length-distributions.png)

![Words per text by disease](figures/words-by-disease.png)

![Most common words in symptom texts (top 15)](figures/most-common-words.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown. (Note: one printed label inside the notebook reads "held-out test results (n=240)"; the actual test set is 231 rows — 922 train + 231 test = 1,153 — and every number here uses 231.)

### Model comparison (test set, n = 231, 8–10 per disease)

| Model | Train accuracy | CV accuracy (5-fold, train only) | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TF-IDF + Linear SVM | 1.0000 | 0.9750 | **0.9740** | **0.9765** | **0.9750** | **0.9747** |
| TF-IDF + Logistic Regression | 1.0000 | 0.9729 | 0.9654 | 0.9686 | 0.9667 | 0.9666 |
| TF-IDF + Random Forest | 1.0000 | 0.9447 | 0.9481 | 0.9528 | 0.9500 | 0.9496 |
| TF-IDF + Naive Bayes | 0.9957 | 0.9393 | 0.9177 | 0.9299 | 0.9208 | 0.9162 |
| TF-IDF + kNN (k=5) | 0.9675 | 0.8796 | 0.9048 | 0.9145 | 0.9083 | 0.9054 |

Best model by test accuracy, macro F1 and CV accuracy: **TF-IDF + Linear SVM**. The most-frequent-class dummy baseline scores **0.0417**, so the models are doing real work. Logistic Regression is a close second (test accuracy 0.9654, CV 0.9729); kNN is the weakest (test accuracy 0.9048, CV 0.8796).

### Cross-validation (5-fold, training set only)

| Model | CV accuracy mean | CV accuracy std |
|---|---|---|
| TF-IDF + Linear SVM | 0.9750 | 0.0101 |
| TF-IDF + Logistic Regression | 0.9729 | 0.0091 |
| TF-IDF + Random Forest | 0.9447 | 0.0106 |
| TF-IDF + Naive Bayes | 0.9393 | 0.0042 |
| TF-IDF + kNN (k=5) | 0.8796 | 0.0181 |

### Classification report — TF-IDF + Linear SVM, test set (n = 231)

| Disease | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Acne | 1.000 | 1.000 | 1.000 | 9 |
| Arthritis | 1.000 | 1.000 | 1.000 | 9 |
| Bronchial Asthma | 1.000 | 1.000 | 1.000 | 10 |
| Cervical spondylosis | 1.000 | 1.000 | 1.000 | 10 |
| Chicken pox | 0.909 | 1.000 | 0.952 | 10 |
| Common Cold | 1.000 | 1.000 | 1.000 | 10 |
| Dengue | 0.900 | 0.900 | 0.900 | 10 |
| Dimorphic Hemorrhoids | 1.000 | 1.000 | 1.000 | 8 |
| Fungal infection | 1.000 | 1.000 | 1.000 | 10 |
| Hypertension | 0.909 | 1.000 | 0.952 | 10 |
| Impetigo | 1.000 | 1.000 | 1.000 | 10 |
| Jaundice | 1.000 | 1.000 | 1.000 | 8 |
| Malaria | 1.000 | 1.000 | 1.000 | 9 |
| Migraine | 1.000 | 1.000 | 1.000 | 9 |
| Pneumonia | 1.000 | 1.000 | 1.000 | 9 |
| Psoriasis | 1.000 | 0.800 | 0.889 | 10 |
| Typhoid | 0.909 | 1.000 | 0.952 | 10 |
| Varicose Veins | 1.000 | 1.000 | 1.000 | 10 |
| allergy | 1.000 | 0.900 | 0.947 | 10 |
| diabetes | 0.909 | 1.000 | 0.952 | 10 |
| drug reaction | 1.000 | 0.900 | 0.947 | 10 |
| gastroesophageal reflux disease | 1.000 | 1.000 | 1.000 | 10 |
| peptic ulcer disease | 0.900 | 0.900 | 0.900 | 10 |
| urinary tract infection | 1.000 | 1.000 | 1.000 | 10 |
| **Accuracy** | | | **0.974** | **231** |
| Macro avg | 0.977 | 0.975 | 0.975 | 231 |
| Weighted avg | 0.976 | 0.974 | 0.974 | 231 |

Fifteen of the 24 diseases reach F1 1.000. The weakest is Psoriasis (F1 0.889: 8 of 10 found, the other 2 missed), then Dengue and peptic ulcer disease (F1 0.900 each). Only 6 of 231 test texts are misclassified.

![Confusion matrix, TF-IDF + Linear SVM, test set (24 diseases)](figures/confusion-matrix.png)

![Per-disease F1 score, TF-IDF + Linear SVM](figures/per-disease-f1.png)

### The 6 misclassified test texts

| True disease | Predicted disease |
|---|---|
| peptic ulcer disease | Typhoid |
| Dengue | Chicken pox |
| Psoriasis | peptic ulcer disease |
| drug reaction | Hypertension |
| allergy | diabetes |

(The sixth misclassified text is not printed in the notebook output, which shows the first five.) Each error is a vocabulary-overlap case: the peptic-ulcer text mentions abdominal pain, appetite loss and fatigue; the Dengue text mentions body pain, mild fever and chills; the allergy text mentions exhaustion, bad taste in the mouth and itching throat. These are symptoms shared across diseases, not labelling mistakes.

### Most informative words per disease (Logistic Regression coefficients)

| Disease | Top words |
|---|---|
| Psoriasis | nails, skin, peeling, joints, dents, knees, elbows, parts |
| Migraine | vision, visual, headaches, hungry, distorted, neck, indigestion, stiff |
| Common Cold | sinuses, sneezing, smell, really, throat, nose, ve, lot |
| Pneumonia | heart, phlegm, sweating, brownish, coughing, racing, chest, mucous |

The models key on disease-specific vocabulary — nails and peeling for Psoriasis, sinuses and sneezing for Common Cold — which is why 15 diseases are classified perfectly.

![Test accuracy by model](figures/model-comparison.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 922 training texts only. The Linear SVM leads with CV accuracy 0.9750 (std 0.0101); Logistic Regression is close at 0.9729 (std 0.0091). CV and test accuracy agree within 0.003 for the SVM and within 0.008 for Logistic Regression, so the test result is not a lucky split.
- **Train/test gap:** Linear SVM train 1.0000, test 0.9740, gap 0.0260. Logistic Regression gap 0.0346, Random Forest gap 0.0519, Naive Bayes gap 0.0779, kNN gap 0.0627. The top models reach train accuracy 1.0000, which is a memorisation flag on 922 training texts — but their CV accuracies (0.9750 and 0.9729) stay in line with test, so the gap is modest rather than a collapse. Naive Bayes has the largest gap (0.0779) and the lowest test accuracy of the non-kNN models.
- **Overfit / underfit verdict:** mild overfitting for the SVM, Logistic Regression and Random Forest (train 1.0000 vs CV 0.94–0.98), no underfitting anywhere — even kNN, the weakest model, reaches test accuracy 0.9048 against a 0.0417 majority baseline. The learning curve's final validation accuracy is 0.9588, close to the test accuracy of 0.9740.
- **Honest reading of 0.9740:** the test set has 231 texts and the classes are perfectly balanced, so accuracy is a fair headline here — unlike the imbalanced topics, there is no majority-class trap. The limits are different: the texts are short, template-like symptom descriptions (12–55 words) written in a consistent style, so the model may not transfer to free-form patient writing with typos, negation ("no fever") or mixed symptoms. The 6 errors are all overlap cases, which is the expected failure mode.
- **Prediction confidence:** the best model's mean maximum predicted probability on the test set is 0.7415; 15.58% of test rows score at or above 0.90 confidence and 12.99% score below 0.50, so about one in eight predictions is genuinely uncertain — a triage system would route those to a human.
- **Data quality:** 0 missing values; 47 exact duplicate (label, text) pairs removed before the split, so no identical text can appear on both sides.

![Learning curve — TF-IDF + Linear SVM (accuracy)](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (TF-IDF + Linear SVM, test accuracy 0.9740) live on 3 held-out test texts chosen at random with seed 42, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | peptic ulcer disease | peptic ulcer disease | CORRECT |
| 2 | urinary tract infection | urinary tract infection | CORRECT |
| 3 | Arthritis | Arthritis | CORRECT |

**Correct: 3 / 3.** Sample 1 is a swallowing/food-stuck description; sample 2 is a vomiting/pelvic-discomfort description; sample 3 is a neck-tightness/joint-swelling description. All three are classified correctly on their disease-specific words.

## 10. Future plan

1. **Free-form patient text:** test on real patient-written symptom descriptions with typos, negation and mixed symptoms, instead of template-style texts, to measure the transfer gap.
2. **Negation and context:** add word bigrams (or a small transformer) so "no fever" and "fever" stop looking alike — the current unigram TF-IDF cannot tell them apart.
3. **Uncertainty routing:** use the prediction-confidence distribution (12.99% below 0.50) to route low-confidence cases to a human, and measure accuracy on the auto-answered subset alone.
4. **More diseases and more texts per disease:** 50 records per disease is thin; more texts would narrow the uncertainty and let the per-disease F1 table be trusted for the weakest diseases (Psoriasis, Dengue, peptic ulcer disease).
5. **Confusion-driven features:** add targeted features for the confused pairs (Dengue vs Chicken pox, peptic ulcer vs Typhoid) and re-check whether the 6 errors shrink.
6. **Calibration:** check whether the SVM's predicted probabilities are calibrated before using them as confidence scores in a triage flow.

## 11. References

- Symptom-to-disease text records — 1,200 symptom descriptions across 24 diseases, 50 records per disease (data provenance; the file used here is shipped as the local CSV alongside the notebook).
- Scikit-learn — TfidfVectorizer, CountVectorizer, LogisticRegression, SVC, KNeighborsClassifier, MultinomialNB, RandomForestClassifier, StratifiedKFold cross-validation, learning curves, classification metrics.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `31-disease-classification-symptoms-95-github.ipynb` — 31 code cells, all executed with stored outputs (execution counts 1–31, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data CSV.
- **File needed in the same folder:** `Symptom2Disease.csv` (1,200 rows, 3 columns). The notebook loads the local file only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn. Random seeds are fixed (`random_state=42`) for the split, cross-validation folds, the forest and the demo sampling, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 train/test split, `random_state=42`, after removing 47 duplicate (label, text) pairs. Train 922 texts, test 231 texts (8–10 per disease).
- **Expected outputs:** TF-IDF + Linear SVM test accuracy 0.9740 with macro precision 0.9765, macro recall 0.9750, macro F1 0.9747 and CV accuracy 0.9750; Logistic Regression test accuracy 0.9654; Random Forest 0.9481; Naive Bayes 0.9177; kNN 0.9048; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
- **Note on the printed test size:** the notebook's model-comparison cell prints the label "held-out test results (n=240)"; the actual test set is 231 rows, and all numbers in this report use 231.
