# Disease Classification from Symptoms (TF-IDF + KNN)
An ML notebook, with a full 30-cell EDA, model training and validation.
Training and results are identical to the checked baseline (same models, same split, same seed where the baseline sets one). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed.
- **Dataset:** Symptom2Disease.csv — 1200 rows, target `label`
- **Notebook:** `disease-classification-symptoms-95.ipynb` (59 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=240)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| KNN (k=5, TF-IDF) | **0.9708** | 0.9766 | 0.9624 | 0.9670 | n/a |
## Graphs
![eda05 target balance](outputs/figures/eda05_target_balance.png)
![eda25 feature target corr](outputs/figures/eda25_feature_target_corr.png)
![confusion matrix](outputs/figures/confusion_matrix.png)
![feature importance](outputs/figures/feature_importance.png)
![learning curve knn](outputs/figures/learning_curve_knn.png)
## What's inside
- `disease-classification-symptoms-95.ipynb` — clean notebook: 59 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), training and validation
- `data/Symptom2Disease.csv` — dataset (1200 rows)
- `outputs/figures/` — 29 PNG charts
- `outputs/tables/` — 26 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 31-disease-classification-symptoms-95
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
disease-classification-symptoms-95.ipynb \
--output disease-classification-symptoms-95.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
