# Week 3: Unsupervised Learning & Tuned Random Forest Evaluation

Focused Week 3 machine learning workflow on the Titanic dataset ($n = 891$; 80/20 stratified train/test split of 712 training and 179 test records), combining 2D Principal Component Analysis (PCA), K-Means clustering across $k = 2\text{–}8$, and a hyperparameter-tuned Random Forest classifier predicting `Survived`.

## Week 3 Workflow

* **Dimensionality Reduction (PCA):** Projects preprocessed passenger features onto two principal components (`PC1` and `PC2`) to inspect variance captured in two dimensions.
* **Partitional Clustering (K-Means, $k = 2\text{–}8$):** Evaluates cluster counts from $k = 2$ through $k = 8$ using inertia, silhouette score, and Davies-Bouldin index.
* **Supervised Classification (Tuned Random Forest):** Runs a 5-fold stratified `GridSearchCV` (32 candidates, 160 total fits) on the training split and evaluates generalization, precision, recall, F1-score, ROC-AUC, and the confusion matrix on the held-out test set ($n = 179$).

## Results

### PCA & K-Means Clustering ($k = 2\text{–}8$)

* **PCA Explained Variance:** `PC1` = `43.83%`, `PC2` = `23.81%`, cumulative (`PC1 + PC2`) = `67.63%`.

| Clusters ($k$) | Inertia | Silhouette Score | Davies-Bouldin Index |
| :--- | :---: | :---: | :---: |
| $k = 2$ | 4382.89 | 0.3863 | 1.2793 |
| $k = 3$ | 3495.70 | 0.3912 | 1.2788 |
| $k = 4$ | 2856.05 | 0.3906 | 1.2238 |
| $k = 5$ | 2428.61 | 0.3854 | 1.1938 |
| $k = 6$ | 2140.77 | 0.3969 | 1.1671 |
| $k = 7$ | 1860.88 | 0.4090 | 1.1041 |
| $k = 8$ **(Peak Metrics)** | **1691.99** | **0.4156** | **1.0688** |

### Tuned Random Forest Evaluation

* **Best Hyperparameters:** `{'rf__max_depth': None, 'rf__min_samples_leaf': 2, 'rf__min_samples_split': 2, 'rf__n_estimators': 100}`
* **Training Accuracy:** `91.15%`
* **Test Accuracy:** `81.01%` (145 / 179 correct)
* **Generalization Gap (Train − Test):** `10.15%`
* **5-Fold Stratified CV Mean Accuracy:** `83.85% (± 1.90%)`
* **Precision (Class `1`):** `0.7778`
* **Recall (Class `1`):** `0.7101`
* **F1-Score (Class `1`):** `0.7424`
* **ROC-AUC:** `0.8344`
* **Test Confusion Matrix (**$n = 179$**):** `[[96, 14], [20, 49]]` (`TN = 96`, `FP = 14`, `FN = 20`, `TP = 49`)

| Class / Average | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Class `0` (Not Survived) | 0.83 | 0.87 | 0.85 | 110 |
| Class `1` (Survived) | 0.78 | 0.71 | 0.74 | 69 |
| Accuracy | — | — | 0.81 | 179 |
| Macro Avg | 0.80 | 0.79 | 0.80 | 179 |
| Weighted Avg | 0.81 | 0.81 | 0.81 | 179 |

## Artifacts & Setup

* **Outputs:** Summary figure (`week3_summary.png`) and report (`week3_report.docx`).
* **Environment Setup:** Place `train.csv` in your working directory and install dependencies:

```bash
pip install numpy pandas scikit-learn matplotlib
```

## Notes & Next Steps

* **Overfitting Check:** With `max_depth=None`, training accuracy reaches `91.15%` against `81.01%` test accuracy (`10.15%` gap); testing bounded depths (such as `4`, `6`, or `8`) or higher `min_samples_leaf` can help reduce overfitting.
* **Recall Trade-Off:** Class `1` recall is `0.7101` with `20` false negatives out of `69` actual positives; threshold tuning or class weighting can be explored if higher recall is desired.
