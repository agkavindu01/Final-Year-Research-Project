# Developing a Goal Mixed-Integer Linear Programming (GILP) Model for Severely Imbalanced Data
### A Comparative Analysis of Variable Selection in Auto Insurance Fraud Detection

![Status](https://img.shields.io/badge/Status-Ongoing%20Research-amber?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white)

![Optimization](https://img.shields.io/badge/Optimization-PuLP%20%7C%20CBC%20Solver-darkgreen?style=for-the-badge)
![LaTeX](https://img.shields.io/badge/Report-LaTeX-008080?style=for-the-badge&logo=latex&logoColor=white)

> **Project Status:** This repository hosts my **final-year undergraduate research project** (`MSF 4126 – Research Project in Mathematics`), which I am **currently working on** at the **Department of Mathematics, Faculty of Science, University of Ruhuna, Sri Lanka**, under the supervision of **Dr. D.M. Samarathunga**. Code, experiments, and documentation are actively being refined as the study progresses.

---

## Overview

Severely imbalanced classification problems—where the minority class accounts for a small fraction of observations (e.g., fraud detection, rare-disease diagnosis, industrial fault detection)—pose a major challenge for conventional variable selection methods. Standard heuristic selectors such as Stepwise Selection, LASSO ($\ell_1$), and tree-based importance rankings lack global optimality guarantees and frequently suppress weak minority-class signals under severe multicollinearity.

This research formulates and benchmarks an exact **Normalized Goal Mixed-Integer Linear Programming (GILP)** framework for discrete feature selection under severe class imbalance (**15.7:1 skew; 5.99% fraud prevalence**) using the **Oracle Auto Insurance Fraud dataset** ($N = 15{,}420$ claims; $p = 123$ one-hot encoded predictors). The proposed model is rigorously compared against four benchmark selectors under a locked cardinality budget of **$k = 34$ features** ($k/p = 0.276$).

---

## Mathematical Formulation (Normalized GILP)

Let $x_j \in \{0,1\}$ indicate whether feature $f_j$ is selected, $c_j = I(f_j; Y)$ denote its Mutual Information relevance with the fraud label, and $q_{ij} = |\phi_{ij}|$ denote pairwise absolute correlation between features $i$ and $j$. Quadratic pairwise terms $x_i x_j$ are linearized exactly via **Fortet–Glover inequalities** ($\binom{123}{2} = 7{,}503$ auxiliary variables $y_{ij}$):

$$\min \; Z = w_1 d_1^- + w_2 d_2^+$$

subject to:
- **Normalized Relevance Goal:** $\frac{1}{k}\sum_{j=1}^{p} c_j x_j + d_1^- - d_1^+ = T_1$
- **Normalized Redundancy Goal:** $\frac{1}{\binom{k}{2}}\sum_{i<j} q_{ij} y_{ij} + d_2^- - d_2^+ = T_2$
- **Strict Cardinality Budget:** $\sum_{j=1}^{p} x_j = k \quad (k = 34)$
- **Fortet–Glover Linearization:** $y_{ij} \le x_i, \; y_{ij} \le x_j, \; y_{ij} \ge x_i + x_j - 1$
- **Categorical Group Parsimony:** $\sum_{j \in S_m} x_j \le N_m - 1 \quad \forall m$
- **Domain Constraints:** $x_j \in \{0,1\}, \; y_{ij} \in [0,1], \; d_1^\pm, d_2^\pm \ge 0$

Using a systematic Pareto weight grid search ($w_1 = 0.95, w_2 = 0.05$), the model is solved to **provable global optimality in 23.79 seconds** using the **Coin-or Branch and Cut (CBC)** solver via PuLP.

---

## Experimental Pipeline

1. **Classical Diagnostics (R):** Evaluated OLS/Linear Probability Model assumption violations (out-of-bound predictions, severe heteroscedasticity, residual skewness/kurtosis, and multicollinearity).
2. **Anti-Leakage Preprocessing (Python):** One-hot encoding ($p = 123$), stratified 80/20 train–test split, feature scaling fitted strictly on training data, and **SMOTE applied exclusively to training folds** so the hold-out test set ($N_{\text{test}} = 3{,}084$; $185$ authentic frauds) remains untouched.
3. **Controlled Benchmarking ($k = 34$):** All five selectors output exactly 34 features and are evaluated using the same downstream **unpenalized Logistic Regression** classifier ($\tau = 0.50$):
   - Classical Stepwise Selection (AIC)
   - LASSO ($\ell_1$-regularized Logistic Regression, tuned to $k = 34$)
   - Random Forest Permutation Importance
   - **Proposed Exact Normalized GILP**
   - Custom Discrete Cuckoo Search (Lévy Flight) Metaheuristic

---

## Key Preliminary Results

Evaluated on the authentic hold-out test set ($N_{\text{test}} = 3{,}084$ claims, $185$ frauds, $k = 34$, $\tau = 0.50$):

| Selection Method | Fraud Recall | Precision | $F_1$ Score | ROC AUC | Claims Flagged (Audit Rate) | Lift | Solve Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stepwise (AIC) | 14.59% | 15.25% | 0.149 | 0.740 | 177 (5.74%) | 2.55× | 49.88 |
| LASSO ($\ell_1$) | 26.49% | **17.56%** | 0.211 | 0.748 | 279 (9.05%) | **2.93×** | 31.64 |
| Random Forest | 41.08% | 14.48% | 0.214 | 0.763 | 525 (17.02%) | 2.42× | 212.27 |
| **Proposed GILP (Exact)** | **50.27%** | 13.86% | **0.217** | 0.763 | 671 (21.76%) | 2.31× | **23.79** |
| Cuckoo Search | **59.46%** | 13.29% | **0.217** | **0.772** | 828 (26.85%) | 2.22× | **0.30** |

### Highlights & Insights
- **Major Recall Improvement:** Exact GILP caught **93 of 185 authentic frauds (50.27% recall)**—**1.9× more frauds than LASSO** and **3.4× more than Stepwise (AIC)**—while solving faster than Stepwise, LASSO, and Random Forest.
- **Computational Feasibility:** Demonstrates that exact combinatorial MILP with 7,503 linearization variables is computationally practical (< 24 s) for moderate-dimensional actuarial datasets.
- **Operational Caseload Trade-off:** Quantifies the precision–recall–audit workload trade-off to support Special Investigation Unit (SIU) capacity planning (e.g., LASSO for strict audit budgets vs. GILP/Cuckoo Search when missed-fraud losses are high).
- **CV-to-Test Rank Inversion:** Revealed that greedy stepwise selection achieved the highest SMOTE cross-validation $F_1$ ($0.924$) yet suffered the worst hold-out recall ($14.59\%$), exposing severe overfitting to synthetic minority samples.

---

## Tech Stack

- **Optimization & Modeling (Python):** `PuLP`, `CBC (Coin-or Branch and Cut)`, `scikit-learn`, `imbalanced-learn` (SMOTE), `NumPy`, `pandas`, `SciPy`, `Matplotlib`, `Seaborn`
- **Statistical Diagnostics (R):** `car`, `lmtest`, `moments`, `tseries`
- **Documentation & Reporting:** `LaTeX` (Report & Beamer Presentation)

---

## Current & Upcoming Work

- [x] Exploratory analysis & classical regression assumption diagnostics in R
- [x] Mathematical formulation of Normalized GILP with Fortet–Glover linearization
- [x] Anti-leakage SMOTE pipeline and 5-way comparative benchmarking ($k = 34$)
- [x] Pareto frontier sensitivity analysis & threshold/caseload diagnostics
- [ ] Final thesis documentation, viva preparation, and code cleanup for full reproducibility
- [ ] Extensions: direct cost-sensitive/likelihood-embedded optimization, nested CV validation, and cross-domain fraud datasets

---

## Author & Affiliation

- **Author:** A.G.K. Gayashan (`SC/2022/12927`)
- **Supervisor:** Dr. D.M. Samarathunga, Senior Lecturer in Mathematics
- **Institution:** Department of Mathematics, Faculty of Science, University of Ruhuna, Matara, Sri Lanka
- **Course:** `MSF 4126 – Research Project in Mathematics` (Final Year Undergraduate Research Project)
