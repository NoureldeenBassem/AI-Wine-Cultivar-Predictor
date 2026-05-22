# Data Classification Using AI
### Decode Labs · AI Internship Program · Project 2

---

## Overview
A production-quality multi-model classification pipeline built in Python. The project loads the UCI Wine Recognition dataset, preprocesses it through a scikit-learn Pipeline, trains and benchmarks four classification algorithms, and delivers a full evaluation suite with rich terminal output and publication-ready visualizations.

---

## Technologies Used

| Library | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Core language |
| scikit-learn | ≥1.3 | ML models, pipeline, metrics |
| pandas | ≥2.0 | Data manipulation |
| numpy | ≥1.25 | Numerical operations |
| matplotlib | ≥3.7 | Visualizations |
| seaborn | ≥0.12 | Heatmaps |

---

## Dataset — UCI Wine Recognition
- **Source:** `sklearn.datasets.load_wine()` (UCI ML Repository)
- **Samples:** 178
- **Features:** 13 chemical properties (alcohol, malic acid, flavanoids, etc.)
- **Classes:** 3 cultivar types (`class_0`, `class_1`, `class_2`)
- **Missing Values:** None

---

## How to Run

```bash
# 1. Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn

# 2. Run the classifier
python src/classifier.py
```

Outputs are saved automatically to `outputs/`:
- `dashboard.png` — model comparison + confusion matrix + feature importance
- `eda.png` — exploratory data analysis plots

---

## Results Summary

| Model | Test Accuracy | CV Score (5-fold) | ROC-AUC |
|---|---|---|---|
| **Random Forest** | **100.00%** | 97.91% ± 2.77% | 1.0000 |
| Support Vector Machine | 97.22% | 99.31% ± 1.38% | 1.0000 |
| Logistic Regression | 97.22% | 97.91% ± 2.77% | 1.0000 |
| Gradient Boosting | 94.44% | 91.60% ± 7.11% | 0.9978 |

---

## Project Structure

```
decode_labs_project2/
├── src/
│   └── classifier.py       # Main pipeline
├── outputs/
│   ├── dashboard.png        # Results visualization
│   └── eda.png              # EDA visualization
├── docs/
│   └── report.md            # Submission report
└── README.md
```
