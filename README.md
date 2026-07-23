# DefectSense

A cross-project software defect prediction system that uses machine learning to identify bug-prone code modules before testing begins — and evaluates whether models trained on one software project generalize to a completely different one.

## Problem Statement

Software testing time is limited, and not all code is equally likely to contain bugs. DefectSense predicts which code modules are defect-prone using historical code metrics, helping prioritize testing effort where it matters most. Unlike most defect prediction projects that train and test on the same codebase, DefectSense specifically evaluates **cross-project generalization** — training on one software project's data and testing on a different one — to study how well these models hold up on code they've never seen before.

## Dataset

We use the NASA PROMISE Software Defect Prediction datasets — publicly available, pre-processed datasets containing code metrics (e.g., lines of code, cyclomatic complexity, Halstead metrics) and a defect label (buggy / not buggy) for real software modules.

Datasets used:
- **KC1**
- **PC1**
- *(add/remove based on which datasets your team ends up using)*

Source: [NASA PROMISE Repository](https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository)

## Tech Stack

- **Python 3**
- **Pandas** — data loading and preprocessing
- **Scikit-learn** — model training and evaluation
- **imbalanced-learn (SMOTE)** — handling class imbalance
- **Matplotlib / Seaborn** — visualizations
- **Jupyter Notebook** — development environment

## Project Structure

```
DefectSense/
├── data/                       # Raw dataset CSVs (KC1, PC1, etc.)
├── notebooks/
│   ├── 01_pipeline.ipynb              # Data loading, cleaning, feature engineering, SMOTE
│   ├── 02_baseline_group_a.ipynb       # Logistic Regression, Decision Tree, Naive Bayes
│   ├── 03_baseline_group_b.ipynb       # Random Forest, SVM, KNN
│   └── 04_cross_project_and_report.ipynb  # Cross-project generalization experiment
├── src/                        # Reusable Python functions (shared preprocessing/eval code)
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

## Methodology

1. **Data Preprocessing** — handle missing values, clean and standardize features.
2. **Feature Engineering** — select and prepare code-metric features (LOC, complexity measures, etc.).
3. **Class Imbalance Handling** — apply SMOTE to address the naturally skewed ratio of buggy vs. non-buggy modules.
4. **Model Training** — train and tune six classical ML algorithms: Logistic Regression, Decision Tree, Naive Bayes, Random Forest, SVM, KNN.
5. **Model Evaluation** — compare all models using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
6. **Cross-Project Generalization** — train the best-performing model(s) on one dataset and test on a separate, unseen dataset to measure how performance degrades across codebases, and analyze which features/patterns fail to transfer.

## Setup Instructions

```bash
# Clone the repo
git clone <repo-url>
cd DefectSense

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Open any notebook in `notebooks/` in VS Code or Jupyter, select the `venv` interpreter as the kernel, and run cells top to bottom.

## Team & Work Division

| Member | Responsibility |
|---|---|
| Person 1 | Data pipeline, preprocessing, feature engineering, class imbalance handling |
| Person 2 | Baseline models — Logistic Regression, Decision Tree, Naive Bayes + evaluation |
| Person 3 | Baseline models — Random Forest, SVM, KNN + evaluation + comparison visualizations |
| Person 4 | Cross-project generalization experiment + final presentation and report |

## Results

*(To be filled in as experiments are completed — include final comparison table of all six models' metrics, and the cross-project performance drop analysis.)*

## Future Work / Extensions

- Incorporate pretrained code embeddings (e.g., CodeBERT) as additional features
- Test generalization across more than two project pairs
- Explore cost-sensitive evaluation (weighting missed defects more heavily than false alarms)

## References

- Sayyad Shirabad, J. and Menzies, T.J. (2005) *The PROMISE Repository of Software Engineering Databases*, University of Ottawa.
