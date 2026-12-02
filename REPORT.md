# Disease Classification from Symptoms (TF-IDF + KNN)
## Complete Report
**Notebook:** `disease-classification-symptoms-95.ipynb` (59 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used where the pipeline sets one:** 42
**What changed in this build:** training and results are identical to the checked baseline — same models, same split, same seed where the baseline sets one. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed. The notebook is code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line.
**Changes made for this environment:**
- The data file is read from the local data/ folder.
- Text is tokenised with a plain lowercase letter pattern and a built-in English stopword list, because the NLTK data download is blocked in this environment; the preprocessing steps (lowercase, tokenise, drop stopwords and non-letters, rejoin) are unchanged.
- The input-file listing walks the local data/ folder.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Symptom2Disease.csv (1200 rows, 3 columns) |
| Models | K-Nearest Neighbours (k=5) on TF-IDF vectors (max 1500 features) |
| Train / test split | 80/20 split, seed 42 |
| Target | `label` — label: 24 diseases, 50 records each (1200 rows) |

What the code does: Symptom text is lower-cased, tokenised, stripped of stopwords and non-alphabetic tokens, then vectorised with TF-IDF (max 1500 features); an 80/20 split (seed 42) is used; a KNN classifier with k=5 is trained and evaluated.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Rows | **1200** |
| Columns | **3** |
| Target | `label` — label: 24 diseases, 50 records each (1200 rows) |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in total** |
| Local copy in this repo | `data/Symptom2Disease.csv` |

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| text_length | 171.8767 | 35.4815 | 60.0 | 170.0 | 317.0 |
| word_count | 30.725 | 6.7072 | 12.0 | 30.0 | 55.0 |

---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | Key finding |
|---|---|---|
| 1 | Dataset shape, columns and data types | 1200 rows x 3 columns; all column types listed in outputs/tables/dtypes.csv |
| 2 | First 10 rows | First 10 records of the file. |
| 3 | Last 10 rows | Last 10 records of the file. |
| 4 | Descriptive statistics (text length, word count) | Descriptive statistics for text length (mean 171.8767 characters) and word count (mean 30.725 words). |
| 5 | Label balance | Label balance: 24 diseases, 50 records each (1200 rows). |
| 6 | Missing values | Literal missing values: 0 in total across all columns. |
| 7 | Duplicates and unique values | Duplicated rows: 0; duplicated symptom texts: 47. |
| 8 | Histograms (text length, word count) | Histograms of symptom text length and word count. |
| 9 | Boxplots and outliers (IQR rule) | Boxplots and IQR outlier counts for text length and word count. |
| 10 | Correlation matrix (numbers) | Correlation between text length and word count. |
| 11 | Correlation heatmap | Correlation heatmap of the same two measures. |
| 12 | Mean text length per disease | Mean symptom text length per disease (bar chart). |
| 13 | Mean word count per disease | Mean symptom word count per disease (bar chart). |
| 14 | Scatter: word count vs text length | Scatter: word count vs text length. |
| 15 | Top 20 words overall | Top 20 words across all symptom texts. most common word: 'and' (2608 uses) |
| 16 | Group means by label | Mean, median, min and max text length and word count per disease. |
| 17 | Boxplot: text length by label | Boxplot: text length by disease label. |
| 18 | Boxplot: word count by disease label | Boxplot: word count by disease label. |
| 19 | Top words for 4 diseases | Top 10 words for each of Psoriasis, Diabetes, Dengue and Migraine. |
| 20 | Density: length vs word count | Density plot of text length vs word count. |
| 21 | Disease mix by text-length band | Disease mix by text-length band (top 6 labels). |
| 22 | Disease mix by word-count band | Disease mix by word-count band (top 6 labels). |
| 23 | Boxplot: text length (top 8 labels) | Boxplot: text length by disease (top 8 labels). |
| 24 | Text-length statistics per disease | Text-length statistics per disease, sorted by mean length. |
| 25 | Common words per disease | Occurrences of 10 common words per disease (heatmap). |
| 26 | Records by text-length band | Records by text_length band. largest band: 151-200 (586 records, 48.83%) |
| 27 | Records by word-count band | Records by word_count band. largest band: 31-50 (596 records, 49.67%) |
| 28 | Records by text-length band (2) | Records by text_length band. largest band: 126-175 (599 records, 49.92%) |
| 29 | Records by word-count band (2) | Records by word_count band. largest band: 26-40 (820 records, 68.33%) |
| 30 | Median length and word count per disease | Median text length and word count per disease. longest median text: Fungal infection (224.0 characters) |
---
## 4. Models
| Step | Settings |
|---|---|
| Model(s) | K-Nearest Neighbours (k=5) on TF-IDF vectors (max 1500 features) |
| Train / test split | 80/20 split, seed 42 |
| Preprocessing | See Section 1 pipeline |
---
## 5. Results
All numbers below are what this project measured by running the code (test set n=240). The notebook title carries a 95% figure. This run measured **0.9708 (233/240)** for the best model.
The majority-class test accuracy is 0.0542, so the model beats guessing the majority class.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | Test n |
|---|---|---|---|---|---|---|
| KNN (k=5, TF-IDF) | **0.9708** | 0.9766 | 0.9624 | 0.9670 | n/a | 240 |

Full table: `outputs/tables/model_comparison.csv`.

Macro-average results for KNN (k=5, TF-IDF) (test set, n=240): precision 0.9766, recall 0.9624, F1 0.9670. Per-class numbers for all 24 diseases are in `outputs/tables/classification_report.csv`.
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Full table: `outputs/tables/cv_table.csv`. Fold scores: 0.8906, 0.8906, 0.8802, 0.9115, 0.9010. **Mean 0.8948, std 0.0106.**

### 6.4 Feature importance
Full table: `outputs/tables/feature_importance.csv`. Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | skin | 0.0443 |
| 2 | also | 0.043 |
| 3 | really | 0.0408 |
| 4 | lot | 0.0392 |
| 5 | pain | 0.0375 |
| 6 | fever | 0.0316 |
| 7 | experiencing | 0.0284 |
| 8 | feeling | 0.0282 |
| 9 | feel | 0.0282 |
| 10 | high | 0.0279 |

### 6.5 Learning curve
Full table: `outputs/tables/learning_curve.csv`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 64 | 0.5550 | 0.3764 |
| 208 | 0.7760 | 0.6636 |
| 352 | 0.8598 | 0.7502 |
| 496 | 0.9128 | 0.8169 |
| 640 | 0.9430 | 0.8642 |

---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (29 files)
| File | Content |
|---|---|
| `confusion_matrix.png` | Confusion matrix (test set) |
| `disease_distribution.png` | Records per disease label |
| `eda05_target_balance.png` | Target balance chart |
| `eda06_missing.png` | Missing values per column |
| `eda08_histograms.png` | Histograms of text length and word count |
| `eda09_boxplots.png` | Boxplots and outliers |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_mean_length_by_label.png` | Feature distribution by target |
| `eda13_mean_wordcount_by_label.png` | Feature distribution by target |
| `eda14_length_vs_wordcount.png` | Feature distribution by target / scatter |
| `eda15_top_words.png` | Scatter plot by target / top words |
| `eda17_length_box_by_label.png` | Boxplot by target |
| `eda18_wordcount_box_by_label.png` | Boxplot by target |
| `eda19_top_words_by_label.png` | Chart |
| `eda20_length_wordcount_density.png` | Pair plot / density plot |
| `eda21_length_band_by_label.png` | Crosstab chart by target |
| `eda22_wordcount_band_by_label.png` | Crosstab chart by target |
| `eda23_length_box_top8.png` | Grouped boxplots by target |
| `eda24_length_stats_by_label.png` | Crosstab / band chart by target |
| `eda25_feature_target_corr.png` | Ranked feature-target association |
| `eda26_text_length_bands.png` | Target rate by band |
| `eda27_word_count_bands.png` | Target rate by band |
| `eda28_text_length_bands.png` | Target rate by band |
| `eda29_word_count_bands.png` | Target rate by band |
| `eda30_rates_by_target.png` | Target rate by group |
| `feature_importance.png` | Feature importance (top 20) |
| `learning_curve_knn.png` | Learning curve |
| `wordcloud_symptoms.png` | Word cloud of symptom texts |
| `wordcloud_symptoms_2.png` | Word cloud of symptom texts |
### Tables — `outputs/tables/` (26 files)
| File | Content |
|---|---|
| `classification_report.csv` | Precision, recall, F1 per class |
| `correlation_matrix.csv` | Feature correlation / association matrix |
| `cv_table.csv` | Cross-validation accuracy per fold |
| `dataset_summary.csv` | Descriptive statistics |
| `dtypes.csv` | Column names, types, non-null counts, unique counts |
| `duplicates_unique.csv` | Unique values per column |
| `eda15_top_words.csv` | Top 20 words in symptom texts |
| `eda19_top_words_by_label.csv` | Top words for 4 diseases |
| `eda21_length_band_by_label.csv` | Crosstab by target (row percentages) |
| `eda22_wordcount_band_by_label.csv` | Crosstab by target (row percentages) |
| `eda24_length_stats_by_label.csv` | Crosstab / band table by target |
| `eda25_feature_target_corr.csv` | Ranked feature-target association |
| `eda26_text_length_bands.csv` | Counts and target rate by band |
| `eda27_word_count_bands.csv` | Counts and target rate by band |
| `eda28_text_length_bands.csv` | Counts and target rate by band |
| `eda29_word_count_bands.csv` | Counts and target rate by band |
| `eda30_rates_by_target.csv` | Target rate by group |
| `feature_importance.csv` | Feature importance (or top TF-IDF terms) |
| `group_means_by_target.csv` | Group means (or rates) by target |
| `head.csv` | First 10 rows |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `missing_zero_counts.csv` | Missing values and zero counts per column |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC per model |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `tail.csv` | Last 10 rows |
| `target_distribution.csv` | Target counts and percentages |
### Other files in this folder
| File | Content |
|---|---|
| `disease-classification-symptoms-95.ipynb` | **The notebook** — 59 code cells, 0 markdown cells, executed, no errors |
| `data/Symptom2Disease.csv` | The dataset (1200 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
| `outputs/models/run_summary.txt` | One-page run summary |
---
## 8. Limitations
1. KNN on TF-IDF is a bag-of-words model: word order and negation are lost, so "no fever" and "fever" look alike.
2. 24 classes with only 50 records each; the test set holds 10 records per disease, so a per-class recall of 0.9 means a single missed record.
3. Symptom descriptions are short written phrases, not clinical notes; results do not transfer to real patient text without new validation.
4. No calibration, no threshold tuning, no external test set.
5. Not a medical device. This is a learning notebook and must not be used to diagnose or to make treatment decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 31-disease-classification-symptoms-95
# 2. Use the project Python environment
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
disease-classification-symptoms-95.ipynb \
--output disease-classification-symptoms-95.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads `data/Symptom2Disease.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`.
