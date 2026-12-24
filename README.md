Formulated and benchmarked an exact Normalized Goal Mixed-Integer Linear Programming (GILP) framework for discrete feature selection under severe class imbalance (15.7:1 skew; 5.99% fraud prevalence) as my final year research project.

Conventional heuristic selectors (Stepwise, LASSO, random forest) lack global optimality guarantees and often suppress weak minority-class signals under multicollinearity. To address this, I built a mathematically exact combinatorial optimization pipeline and evaluated it against four benchmark selectors under a locked budget of k = 34 features.

Key Contributions & Results:
• Exact Optimization Model: Jointly maximized Mutual Information relevance and minimized pairwise correlation redundancy via Fortet–Glover linearization (7,503 auxiliary variables) and categorical group constraints, solved to provable global optimality in 23.79 s using the CBC branch-and-cut solver.
• Controlled Anti-Leakage Benchmarking: Evaluated GILP against Stepwise (AIC), LASSO (L1), Random Forest Permutation Importance, and a custom Discrete Cuckoo Search (Lévy Flight) metaheuristic using stratified 80/20 splits, training-only SMOTE, and an untouched hold-out test set (3,084 claims; 185 frauds).
• Minority-Class Detection Gain: GILP achieved 50.27% fraud recall (93/185 frauds caught; F1 = 0.217; AUC = 0.763) catching 1.9× more frauds than LASSO (26.49% recall) and 3.4× more than Stepwise (14.59% recall), while solving faster than Stepwise, LASSO, and Random Forest.
• Operational Insights: Quantified the precision–recall–audit caseload trade-off (lift vs. claim flagging rate) to guide Special Investigation Unit (SIU) capacity planning, and demonstrated CV-to-test rank inversion caused by greedy overfitting on synthetic minority samples.

Tech Stack: Python (PuLP, CBC Solver, scikit-learn, imbalanced-learn, NumPy, pandas, SciPy, Matplotlib/Seaborn), R (regression diagnostics), LaTeX.
