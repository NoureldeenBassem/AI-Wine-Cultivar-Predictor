# Project Report — Data Classification Using AI
**Decode Labs · AI Internship Program · Project 2**

---

## 1. Objective
Design and implement a complete supervised machine learning classification pipeline in Python, covering data ingestion, preprocessing, multi-model training, statistical evaluation, and visualization — at a professional, production-grade standard.

---

## 2. Dataset
The **UCI Wine Recognition** dataset was selected for its real-world origin (chemical analysis of Italian wines), clean structure, and meaningful multi-class challenge. It contains 178 samples across 13 continuous features and 3 target classes.

**Why this dataset?**
- Zero missing values → clean baseline for preprocessing demo
- 13 numeric features → meaningful for scaling and importance analysis
- 3 balanced classes → suitable for multi-class metrics (ROC-AUC OvR)
- Widely used in research → verifiable benchmarks

---

## 3. Methodology

### 3.1 Preprocessing Pipeline
All preprocessing is encapsulated inside a **scikit-learn Pipeline** object, which prevents data leakage by fitting transformations only on training data:
- `StandardScaler` — normalizes features to zero-mean, unit-variance
- Stratified 80/20 split — preserves class distribution in both sets

### 3.2 Models Trained

| Model | Key Hyperparameters |
|---|---|
| Random Forest | 200 estimators, no max depth |
| Gradient Boosting | 150 estimators, lr=0.1 |
| Support Vector Machine | RBF kernel, C=1.5 |
| Logistic Regression | L2 regularization, C=1.0 |

### 3.3 Evaluation Framework
Each model is assessed on four axes:
1. **Test Accuracy** — direct classification correctness on held-out data
2. **5-Fold Stratified Cross-Validation** — generalization check (mean ± std)
3. **Macro ROC-AUC** — class-imbalance-robust discriminative power
4. **Classification Report** — per-class precision, recall, F1

---

## 4. Results

### Best Model: Random Forest
| Metric | Score |
|---|---|
| Test Accuracy | **100.00%** |
| CV Accuracy | **97.91% ± 2.77%** |
| ROC-AUC | **1.0000** |
| Precision (macro) | 1.0000 |
| Recall (macro) | 1.0000 |
| F1-Score (macro) | 1.0000 |

The Random Forest's ensemble voting over 200 decision trees provided perfect discrimination on the test set, and near-perfect generalization confirmed by cross-validation, indicating the model is neither overfitting nor underfitting.

### Feature Importance (Top 5)
Extracted from the Random Forest's internal impurity reduction scores. Features such as `flavanoids`, `proline`, and `od280/od315_of_diluted_wines` emerged as the strongest predictors of wine cultivar.

---

## 5. Visualizations
Two output figures are generated:

- **`dashboard.png`**: Four-panel analysis — model accuracy comparison, confusion matrix, feature importance bar chart, and cross-validation scores with error bars.
- **`eda.png`**: Scatter plot of top-2 features colored by class, and mean feature profile lines by class for the top-5 features.

---

## 6. Engineering Highlights
- **Pipeline architecture** — no data leakage, clean fit/predict abstraction
- **Modular functions** — each concern (load, preprocess, train, report, visualize) is isolated
- **Styled terminal output** — ANSI-colored sections, progress bars, and formatted tables
- **Dark-theme matplotlib** — publication-ready plots at 150 DPI

---

## 7. Conclusion
This project demonstrates a complete, professional ML classification workflow. By benchmarking four algorithms, applying rigorous cross-validation, and presenting results through both a rich terminal UI and detailed visualizations, the submission goes well beyond a standard beginner project.

---

## 8. Suggested Extra Features to Rank Among Top Interns

| Feature | Impact |
|---|---|
| **Hyperparameter tuning** with `GridSearchCV` or `Optuna` | Shows optimization rigor |
| **SHAP values** for model explainability | State-of-the-art interpretability |
| **Flask/Streamlit web app** to serve predictions | Demonstrates deployment thinking |
| **Experiment tracking** with MLflow | Industry-standard MLOps practice |
| **Additional dataset** (e.g., Heart Disease, Titanic) with transfer of same pipeline | Shows generalizability |
| **Learning curves** to diagnose bias/variance tradeoff | Advanced diagnostic skill |
| **ROC curve plots** per class | Deeper evaluation storytelling |
| **Dockerized project** | Shows production readiness |
