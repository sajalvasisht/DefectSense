# DefectSense: Cross-Project Software Defect Prediction via Machine Learning, Rigorous Evaluation, and Domain Generalization Analysis

**Academic Project & Research Report for Continuous Evaluation**  
**Author:** DefectSense Project Team  
**Dataset:** NASA PROMISE Repository (KC1 & PC1)  
**Code Repository:** `DefectSense/`  

---

## Abstract

Software testing is an expensive, resource-constrained phase in the software development lifecycle. Machine learning-based Software Defect Prediction (SDP) aims to identify defect-prone code modules before manual code inspection or testing begins, allowing Quality Assurance (QA) teams to optimize test allocation. This research conducts an end-to-end empirical study evaluating six classical machine learning algorithms—**Logistic Regression, Decision Trees, Naïve Bayes, Random Forest, Support Vector Machines (SVM), and K-Nearest Neighbors (KNN)**—alongside **Gradient Tree Boosting** on real-world NASA PROMISE software telemetry datasets (`KC1` and `PC1`). 

We implement a rigorous, leakage-free modeling pipeline incorporating **Stratified Cross-Validation**, **SMOTE oversampling**, and **Cost-Sensitive Class Weighting**. We perform systematic hyperparameter tuning, empirical bias-variance decomposition, decision threshold optimization, and effort-aware defect prediction (measuring defect recall within the top 20% of highest-risk code modules). Furthermore, we investigate the fundamental challenge of **Cross-Project Defect Prediction (CPDP)** by transferring models between disparate projects, quantifying domain shift degradation. Finally, controlled ablation experiments evaluate the utility of **Principal Component Analysis (PCA)** and **Mutual Information Feature Selection**, demonstrating why retaining all 20 code metrics without dimensional reduction yields superior predictive stability. The findings provide practical guidelines for deploying automated defect prediction in commercial software engineering workflows.

---

## 1. Introduction & Motivation

Software systems are increasingly complex, often comprising thousands of modules and millions of lines of code. Complete exhaustive testing is mathematically and economically infeasible. Defect prediction models leverage static software measurements—such as McCabe cyclomatic complexity and Halstead software science metrics—to predict module defect-proneness early in development.

### 1.1 Problem Statement
While within-project defect prediction has been extensively studied, newly initiated projects lack historical defect data, necessitating **Cross-Project Defect Prediction (CPDP)**—training a model on an established project and applying it to a distinct, unseen codebase. However, differences in development team culture, problem domains, coding standards, and baseline defect densities create severe distribution shifts (covariate and concept drift), leading to dramatic performance degradation.

### 1.2 Core Research Questions
- **RQ1 (Model Efficacy):** Which supervised learning paradigm achieves the highest balance of Recall and Precision on software metric features under severe class imbalance?
- **RQ2 (Class Imbalance Mitigation):** Does synthetic sample generation (SMOTE) outperform cost-sensitive algorithmic adjustment (`class_weight='balanced'`), and what are the operational risks?
- **RQ3 (Dimensionality & Feature Selection):** Does reducing feature collinearity via PCA or Mutual Information feature selection improve model discriminability?
- **RQ4 (Model Complexity & Bias-Variance):** Do complex ensemble architectures (Random Forest, Gradient Boosting) justify their complexity over simpler linear models for software telemetry?
- **RQ5 (Cross-Project Transferability):** How severely does predictive capability degrade under cross-project domain transfer, and does effort-aware ranking survive the transfer?

---

## 2. Dataset Architecture & Empirical Characteristics

The study utilizes two benchmark software repositories from the **NASA Metrics Data Program (MDP) / PROMISE Repository**:

1. **KC1 (C++ Telecommunications System):** 2,109 modules representing a large ground-based telemetry processing system.
2. **PC1 (Flight Software System):** 1,109 modules from an earth-orbiting satellite flight system.

### 2.1 Feature Definitions
The feature matrix consists of 21 attributes (20 static code metrics and 1 binary defect target `defects`):

| Category | Features | Description & Measurement |
| :--- | :--- | :--- |
| **Line Counts** | `loc`, `lOCode`, `lOComment`, `lOBlank` | Total lines of code, executable code lines, comment lines, and blank lines. |
| **McCabe Complexity** | `v(g)`, `ev(g)`, `iv(g)` | Cyclomatic complexity (linearly independent paths), essential complexity, and module design complexity. |
| **Halstead Base** | `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd` | Unique operators ($\eta_1$), unique operands ($\eta_2$), total operators ($N_1$), total operands ($N_2$). |
| **Halstead Derived** | `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t` | Program length ($N$), Volume ($V$), Level ($L$), Difficulty ($D$), Intelligence ($I$), Effort ($E$), Bugs ($B$), Time to program ($T$). |
| **Graph Structure** | `branchCount` | Number of decision branches in the module control flow graph. |
| **Target Variable** | `defects` | Binary boolean indicator (`True` = defective, `False` = defect-free). |

### 2.2 Empirical Data Hygiene & Characteristics
Our exploratory data analysis (`01_pipeline.ipynb`) revealed critical statistical phenomena:

1. **Extreme Class Imbalance:**
   - Combined Dataset: 2,164 unique modules after cleaning.
   - Train Split ($N=1,731$): Defect-free = $1,424$ ($82.3\%$), Defective = $307$ ($17.7\%$).
   - Raw `PC1` has a baseline defect rate of only $\approx 6.9\%$, whereas `KC1` has $\approx 15.4\%$.
2. **Heavy-Tailed Skewness:**
   - Software metrics do not follow a Gaussian distribution; they follow extreme power-law distributions.
   - Features exhibit positive skewness exceeding $8.78$ (`locCodeAndComment`), $7.70$ (`t`, `e`), and $6.57$ (`lOComment`).
3. **Data Redundancy & Feature Elimination:**
   - Feature `loccodeandcomment` was eliminated due to near-zero unique variance and direct linear redundancy with `lOComment` and `lOBlank`.
   - Exact duplicates and identical feature vectors across projects were resolved to prevent cross-contamination.

---

## 3. Methodological Pipeline & System Architecture

```mermaid
flowchart TD
    A["Raw Data (KC1 & PC1)"] --> B["Schema Normalization & Cleaning"]
    B --> C["Deduplication & Anomaly Removal"]
    C --> D["Stratified Train-Test Split (80/20)"]
    D --> E["Cross-Validation Pipeline (5-Fold Repeated)"]
    
    subgraph CV_Fold["Inside Each Cross-Validation Fold"]
        F["StandardScaler (Fit on Train Fold)"] --> G["SMOTE / Class Weighting (Train Fold Only)"]
        G --> H["Model Fitting & Hyperparameter Tuning"]
    end
    
    E --> CV_Fold
    CV_Fold --> I["Out-of-Fold Evaluation (ROC-AUC, PR-AUC, F1)"]
    I --> J["Threshold Optimization & Effort-Aware Top 20% Recall"]
    J --> K["Unseen Test Set Final Validation"]
    J --> L["Cross-Project Generalization (KC1 <--> PC1)"]
```

### 3.1 Preventing Data Leakage
A primary methodological flaw in published defect prediction papers is applying scaling or SMOTE across the entire dataset prior to splitting. In DefectSense:
- Transformations are strictly encapsulated within an `imblearn.pipeline.Pipeline`.
- `StandardScaler` computes $\mu$ and $\sigma$ solely from training folds and applies them to validation folds.
- Synthetic oversampling (**SMOTE**) is performed solely on training folds; validation and test sets remain unadulterated and true to real-world operational distributions.

---

## 4. Empirical Evaluation & Benchmark Results

### 4.1 Baseline Classification Suite (Default Parameters)
Initial benchmarking across the six required classification paradigms on the held-out test set ($N=433$, $77$ defects):

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.744 | 0.369 | **0.623** | **0.464** | **0.770** |
| **Random Forest** | **0.799** | **0.431** | 0.403 | 0.416 | 0.769 |
| **Support Vector Machine (RBF)** | 0.714 | 0.333 | 0.610 | 0.431 | 0.723 |
| **Decision Tree** | 0.760 | 0.364 | 0.468 | 0.409 | 0.645 |
| **K-Nearest Neighbors (KNN)** | 0.672 | 0.288 | 0.571 | 0.383 | 0.677 |
| **Gaussian Naïve Bayes** | 0.769 | 0.365 | 0.403 | 0.383 | 0.663 |

*Insight:* Accuracy is a misleading metric for imbalanced data. A trivial classifier predicting all modules as defect-free achieves $82.3\%$ accuracy with zero utility. Logistic Regression achieved the highest baseline F1 ($0.464$) and balanced Recall ($62.3\%$).

---

### 4.2 Leakage-Free 5-Fold Stratified Cross-Validation & Hyperparameter Tuning
Using `GridSearchCV` nested inside the CV pipeline optimizing for $F1$:

| Model | Tuned Hyperparameters | CV F1 (Mean $\pm$ Std) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM** | $C=10, \gamma=\text{'scale'}$ | $0.388 \pm 0.041$ | 0.730 | 0.351 | **0.610** | **0.445** | 0.723 |
| **Logistic Regression** | $C=0.01$ | $0.382 \pm 0.033$ | 0.725 | 0.341 | 0.584 | 0.431 | 0.746 |
| **Random Forest** | $n=200, \text{depth}=5, \text{leaf}=1$ | $0.382 \pm 0.082$ | **0.778** | **0.396** | 0.468 | 0.429 | **0.762** |
| **KNN** | $k=21, \text{weights}=\text{'uniform'}$ | $0.372 \pm 0.014$ | 0.672 | 0.288 | 0.571 | 0.383 | 0.677 |
| **Decision Tree** | $\text{depth}=3, \text{leaf}=20$ | $0.365 \pm 0.032$ | 0.734 | 0.344 | 0.545 | 0.422 | 0.699 |
| **Gaussian Naïve Bayes** | $\text{smoothing}=10^{-9}$ | $0.291 \pm 0.064$ | 0.769 | 0.365 | 0.403 | 0.383 | 0.663 |

---

## 5. Model Diagnostics & Advanced Methodological Investigations

### 5.1 Bias-Variance Trade-off & Overfitting Analysis
To visualize the transition from underfitting to overfitting, we plotted the validation curve for a Decision Tree across maximum depth parameter $d \in [1, 15]$ (`02_models.ipynb` Cell 11):

```
F1 Score
 1.00 |                                            * * * (Train F1 -> 1.00)
 0.80 |                                 *  *  *  * 
 0.60 |                      *  *  *  *
 0.40 |          *  *  *  * - - - - - - - - - - - - (CV F1 plateaus at 0.36-0.38)
 0.20 |  *  *  * 
 0.00 +-------------------------------------------------> Tree Depth (1 to 15)
         (Underfit: d=1)    (Optimal: d=3-5)    (Severe Overfit: d > 8)
```

- **Generalization Gap Table:**
  - **Random Forest:** Train F1 = $0.627$, CV F1 = $0.382$ $\rightarrow$ **Gap = $+0.245$** (Significant Overfitting)
  - **SVM:** Train F1 = $0.544$, CV F1 = $0.388$ $\rightarrow$ **Gap = $+0.156$**
  - **Logistic Regression:** Train F1 = $0.402$, CV F1 = $0.382$ $\rightarrow$ **Gap = $+0.020$** (Optimal Stability)
  
*Conclusion:* Unconstrained tree models memorize synthetic SMOTE boundaries. Logistic Regression exhibits virtually zero generalization gap, offering the most stable deployable model.

---

### 5.2 Decision Threshold Optimization & Effort-Aware Metrics
Standard classifiers output predictions at an arbitrary probability threshold of $\tau = 0.5$. In software testing, resources are limited, and testing teams typically inspect only the top $20\%$ highest-risk modules (Effort-Aware Defect Prediction).

Using Out-Of-Fold Precision-Recall curve optimization (`02_models.ipynb` Cell 12):

| Model | F1 @ Default ($\tau=0.5$) | F1 @ Tuned $\tau$ | Recall @ Tuned $\tau$ | Flagged Modules % | **Recall in Top 20% Code** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.429 | **0.468** | 0.558 | 29.8% | **58.4%** |
| **Logistic Regression** | 0.431 | 0.457 | **0.623** | 37.4% | 53.2% |
| **Decision Tree** | 0.422 | 0.441 | 0.506 | 28.6% | 46.8% |
| **KNN** | 0.383 | 0.436 | 0.558 | 36.3% | 48.1% |
| **SVM** | 0.445 | 0.436 | 0.545 | 34.6% | 46.8% |

*Key Finding:* By inspecting just the **top 20% of modules ranked by Random Forest**, QA engineers capture **$58.4\%$ of all defects** in the system, cutting required code review effort by $80\%$.

---

## 6. Controlled Experiments & Model Architecture (`03_experiments.ipynb`)

To address model refinement without unnecessary engineering complexity, systematic experiments were conducted using **Repeated Stratified 5-Fold Cross-Validation (25 iterations)**:

### 6.1 Experiment A: Class Imbalance Mitigation Strategy
| Imbalance Strategy | F1 Mean | F1 Std | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **No Balancing** | 0.156 | 0.042 | 0.700 | 0.355 |
| **SMOTE Pipeline** | **0.383** | 0.040 | 0.701 | 0.356 |
| **Algorithmic Class Weights** (`balanced`) | **0.382** | 0.038 | **0.706** | **0.360** |

*Verdict:* `class_weight='balanced'` achieves statistical parity with SMOTE while generating zero synthetic points and running $3\times$ faster without synthetic boundary noise.

---

### 6.2 Experiment B: Dimensionality Reduction (PCA) Ablation
Testing whether projecting features onto principal components (retaining $95\%$ cumulative variance) improves linear separation:

| Model Configuration | F1 Mean | F1 Std | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Without PCA (Full 20 Features)** | **0.382** | 0.038 | **0.706** | **0.360** |
| **With PCA (95% Variance)** | 0.364 | 0.047 | 0.667 | 0.307 |

*Verdict:* **PCA actively degrades performance.** Software metrics carry non-linear domain semantics (e.g., specific thresholds of McCabe complexity); linear combinations obscure the predictive boundaries.

---

### 6.3 Experiment C: Feature Selection (Mutual Information)
Evaluating `SelectKBest` with Mutual Information for $k \in \{5, 10, 15, 20\}$:

| Feature Subset | F1 Mean | F1 Std | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Top 5 Features** | 0.380 | 0.035 | 0.706 | 0.359 |
| **Top 10 Features** | 0.380 | 0.040 | **0.709** | **0.361** |
| **Top 15 Features** | 0.376 | 0.041 | **0.709** | 0.360 |
| **All 20 Features** | **0.382** | 0.038 | 0.706 | 0.360 |

*Verdict:* Feature selection yields identical performance within cross-validation variance. Retaining all 20 features provides the most robust multi-metric coverage.

---

### 6.4 Experiment D: Gradient Boosting vs. Random Forest vs. Logistic Regression
Comparing sequential boosting (`GradientBoostingClassifier`) against bagging and linear models:

| Model Architecture | CV F1 Mean | CV ROC-AUC | Test Recall | Test F1 | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | **0.382** | **0.706** | **0.636** | **0.462** | **0.508** |
| **Gradient Boosting (SMOTE)** | 0.368 | 0.679 | 0.532 | 0.400 | 0.401 |
| **Random Forest (Balanced)** | 0.331 | 0.669 | 0.442 | 0.436 | 0.392 |
| **Gradient Boosting (Default)** | 0.075 | 0.679 | 0.065 | 0.118 | 0.433 |

*Verdict:* Default Gradient Boosting fails on imbalanced data because it lacks internal class weighting. Even with SMOTE, tree boosting does not surpass Logistic Regression on PR-AUC ($0.508$ vs $0.401$). **Logistic Regression is the champion architecture.**

---

## 7. Cross-Project Defect Prediction (CPDP) Generalization

To test real-world transferability, models trained exclusively on `KC1` were tested on `PC1`, and vice-versa:

| Model | Evaluation Setting | ROC-AUC | Recall | Precision | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | KC1 $\to$ KC1 (Within-Project CV) | 0.677 | 0.568 | 0.393 | 0.463 |
| **Logistic Regression** | **KC1 $\to$ PC1 (Cross-Project)** | **0.762** | **0.899** | **0.113** | **0.201** |
| **Logistic Regression** | PC1 $\to$ PC1 (Within-Project CV) | 0.824 | 0.614 | 0.200 | 0.301 |
| **Logistic Regression** | **PC1 $\to$ KC1 (Cross-Project)** | **0.632** | **0.197** | **0.463** | **0.277** |
| **Random Forest** | KC1 $\to$ KC1 (Within-Project CV) | 0.675 | 0.416 | 0.450 | 0.429 |
| **Random Forest** | **KC1 $\to$ PC1 (Cross-Project)** | 0.677 | 0.696 | 0.100 | 0.175 |
| **Random Forest** | PC1 $\to$ PC1 (Within-Project CV) | 0.824 | 0.443 | 0.254 | 0.314 |
| **Random Forest** | **PC1 $\to$ KC1 (Cross-Project)** | 0.579 | 0.111 | 0.389 | 0.173 |

### 7.1 Analysis of Domain Shift
1. **The False Alarm Explosion (KC1 $\to$ PC1):**
   `KC1` modules have higher complexity and a higher defect base rate ($15.4\%$). When the model is applied to `PC1` (base rate $6.9\%$), it flags modules too aggressively, yielding high recall ($89.9\%$) but catastrophic precision ($11.3\%$).
2. **The Defect Blindspot (PC1 $\to$ KC1):**
   Conversely, a model trained on `PC1` expects conservative complexity thresholds. When applied to `KC1`, it misses $80.3\%$ of actual defects (Recall = $19.7\%$).
3. **Effort-Aware Retention:**
   In cross-project ranking (`results/top20_recall_cross_project.csv`), Logistic Regression achieved **$46.4\%$ defect recall in the top 20% of code** for KC1 $\to$ PC1, proving that *relative ranking* transfers much better than *binary classification thresholds*.

---

## 8. Threats to Validity

1. **Construct Validity:** Defect labels in the PROMISE repository are binary flags and do not capture defect severity (e.g., critical security flaws vs. cosmetic bugs).
2. **Internal Validity:** Potential noise in NASA legacy datasets (contradictory duplicate vectors) was mitigated through programmatic deduplication and within-fold cross-validation pipelines.
3. **External Validity:** Findings are evaluated on C++ and C flight telemetry software. Generalization to modern web architectures (e.g., microservices, Python/TypeScript) requires re-calibration with modern churn metrics.

---

## 9. Conclusion & Recommendations

1. **Model Selection:** Logistic Regression with `class_weight='balanced'` represents the Pareto-optimal solution, providing superior PR-AUC ($0.508$), near-zero overfitting gap ($0.020$), and full parameter interpretability.
2. **Pipeline Simplicity:** Neither PCA nor feature selection improved performance over the full 20-metric set.
3. **Practical Deployment:** In cross-project environments, binary probability thresholds should be discarded in favor of **effort-aware percentile ranking**, allocating review time to the top $20\%$ flagged modules.

---

# 10. Presentation & Slide Deck Material (PPT Ready)

Use this structured outline to build your evaluation presentation:

### Slide 1: Title & Overview
- **Title:** DefectSense: Cross-Project Software Defect Prediction
- **Subtitle:** Machine Learning Benchmarking, Validation, and Domain Transfer on NASA Telemetry Data
- **Key Takeaway:** An empirical study of 7 ML models on 2,164 software modules, proving that calibrated linear models beat complex ensembles under severe class imbalance.

### Slide 2: Problem Statement & Industrial Motivation
- **The QA Dilemma:** 100% code testing is impossible; QA teams need early detection of bug-prone modules.
- **The Challenge:** Historical data is absent in new projects $\rightarrow$ Cross-Project Defect Prediction (CPDP) is mandatory.
- **Dataset:** NASA PROMISE (`KC1` = C++ Ground System; `PC1` = Satellite Flight Software).

### Slide 3: Exploratory Data Analysis & Challenges
- **Extreme Class Imbalance:** $\approx 82\%$ defect-free vs. $18\%$ defective modules.
- **Heavy Skewness:** Feature skewness up to $8.78$ in line counts and Halstead effort.
- **Multicollinearity:** Halstead metrics are mathematical derivations of operator/operand counts.

### Slide 4: Methodology & Leakage-Free Pipeline
- **Pipeline Architecture:** `StandardScaler` + `SMOTE` / `class_weight` inside `imblearn.pipeline.Pipeline`.
- **Validation Protocol:** 5-Fold Stratified Cross-Validation + Repeated $5 \times 5$ CV (25 runs).
- **Core Principle:** Zero data leakage—resampling and scaling strictly isolated to training folds.

### Slide 5: Comprehensive Classifier Benchmark
- *Include Table from Section 4.2*: Compare all 6 syllabus classifiers + Gradient Boosting.
- **Top Performers:**
  - Highest PR-AUC: Logistic Regression ($0.508$)
  - Highest Recall: Logistic Regression ($63.6\%$)
  - Highest Precision: Random Forest ($43.0\%$)

### Slide 6: Bias-Variance & Overfitting Analysis
- **Decision Tree Validation Curve:** Shows transition from underfitting ($d=1$) to optimal ($d=3-5$) to severe memorization ($d>8$).
- **Generalization Gap:**
  - Random Forest Gap: $+0.245$ (Overfitting)
  - Logistic Regression Gap: $+0.020$ (High generalization stability)

### Slide 7: Scientific Ablation Studies (The Experimentation Notebook)
- **PCA Experiment:** Proves dimensionality reduction reduces F1 from $0.382 \to 0.364$.
- **Feature Selection:** Top 5 vs. Top 20 features show identical performance; keep all 20.
- **Ensemble vs. Linear:** Shows why Gradient Boosting fails without class weighting ($F1=0.075$) and why Logistic Regression remains champion.

### Slide 8: Cross-Project Generalization (CPDP) Findings
- **The Covariate Shift Problem:**
  - KC1 $\to$ PC1: High recall ($89.9\%$), precision collapses ($11.3\%$).
  - PC1 $\to$ KC1: Conservative predictions, misses $80\%$ of defects.
- **The Solution:** Effort-aware percentile ranking captures $\approx 46-58\%$ of defects in the top 20% of code across projects.

### Slide 9: Conclusion & Summary
- **Simplicity Wins:** Calibrated linear models with class weights provide the best balance of recall, precision, and zero overfitting.
- **Operational Recommendation:** Deploy effort-aware ranking to cut manual QA review effort by $80\%$.
