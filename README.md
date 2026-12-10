# Sciqus Technical Assessment — AI/ML Tasks

This repository contains my complete solutions, diagnostic evaluation, and documentation for **AI Task 1** and **AI Task 2**.

## Repository Structure
* `Task_1/machine_failure_prediction.ipynb` — End-to-end predictive maintenance pipeline with leak-free preprocessing, physics-informed features, cross-validation, out-of-fold threshold tuning, permutation importance, and error analysis.
* `Task_1/Dataset.csv` — Industrial machine sensor dataset (10,000 rows, 10 columns).
* `Task_2/AI_Task_2_Model_Evaluation.ipynb` — Diagnostic audit identifying target leakage, pure noise features, and class imbalance traps in the provided binary classification notebook.

---

## AI Task 1: Industrial Machine Failure Prediction (`Task_1/machine_failure_prediction.ipynb`)

### 1. Understanding of the Data
* **Dataset:** 10,000 rows and 10 columns of industrial machine sensor readings (`Dataset.csv`) with zero missing values.
* **Target (`Target`):** Binary classification (`0` = Normal Operation, `1` = Machine Failure).
* **Severe Class Imbalance:** 9,661 rows (96.61%) are normal (`0`) and only 339 rows (3.39%) are failures (`1`). A majority-class `DummyClassifier` scores **96.61% accuracy** while catching zero failures, demonstrating why accuracy is unsuitable here.
* **Target Leakage & Label Noise:**
  * `Failure Type` gives the post-failure diagnosis in text (e.g., *Power Failure*, *Overstrain Failure*). Including it as an input feature would cause target leakage, so it was dropped before modeling.
  * Cross-tabulating `Target` vs. `Failure Type` revealed 27 inconsistent labels: 18 `"Random Failures"` rows marked `Target = 0` and 9 `"No Failure"` rows marked `Target = 1`.
  * `UDI` and `Product ID` are row/serial identifiers (`Product ID` prefixes `L`/`M`/`H` duplicate the `Type` column) and were dropped.

### 2. Preprocessing & Feature Engineering
* **Physics-Informed Features:**
  * `Temp_Diff_K = Process temperature [K] - Air temperature [K]`: Measures the cooling thermal gradient linked to heat dissipation failures.
  * `Mechanical_Power_W = Torque [Nm] * (Rotational speed [rpm] * 2 * pi / 60)`: Computes mechanical power in Watts to capture power and overstrain limits.
  * `Wear_Torque_Load = Torque [Nm] * Tool wear [min]`: Captures cumulative mechanical stress on degrading tools.
* **Leak-Free Pipeline:** Used an 80/20 stratified train-test split (`stratify=y`) and isolated `OneHotEncoder(drop="first")` and `StandardScaler` inside a scikit-learn `ColumnTransformer` fit strictly on training folds.

### 3. Model Selection & Cross-Validation
Evaluated three models using **5-fold Stratified Cross-Validation** on the 8,000 training samples:
* **DummyClassifier (Majority Class):** ROC-AUC = `0.5000` | PR-AUC = `0.0339` | F1 (at 0.5) = `0.0000`
* **LogisticRegression (`class_weight="balanced"`):** ROC-AUC = `0.9233` | PR-AUC = `0.4587` | F1 (at 0.5) = `0.2716`
* **RandomForestClassifier (`n_estimators=200, max_depth=12, min_samples_leaf=3, class_weight="balanced"`):** ROC-AUC = `0.9783` | PR-AUC = `0.8882` | F1 (at 0.5) = `0.8664`

Random Forest was selected because machine failures occur at non-linear sensor threshold combinations, while `max_depth=12` and `min_samples_leaf=3` regularize against overfitting on the minority class.

### 4. Model Evaluation & Error Analysis
* **Threshold Selection & Trade-Off Analysis:** Selected the F1-optimal probability cutoff (`0.520`) strictly from 5-fold training out-of-fold predictions (`cross_val_predict`) to avoid test leakage. Lowering the cutoff from `0.52` to `0.30` catches only 6 additional training failures (`224 -> 230`) while increasing false alarms from `20` to `98` (~13 false alarms per extra failure caught), showing that `0.520` is the sensible choice unless breakdown costs exceed 13x inspection costs.
* **Hold-Out Test Results (2,000 samples, 68 failures):**
  * **Test ROC-AUC:** `0.9862` | **Test PR-AUC:** `0.8864`
  * **Minority Class (`1`) Performance:** Precision = `0.9333` | Recall = `0.8235` | F1-Score = `0.8750` (`56/68` failures caught with only `4` false alarms out of `1,932` normal runs).
* **Feature Importance & Error Breakdown:**
  * Permutation importance on the test set showed `Rotational speed [rpm]` (0.3880 PR-AUC drop) and `Temp_Diff_K` (0.2581 drop) are the strongest drivers, while raw air/process temperatures drop to ~0 because their signal is captured in `Temp_Diff_K`.
  * Of the 12 missed test failures, 8 were `Tool Wear Failure` edge cases, 2 were noisy `"No Failure"` rows labeled `Target = 1`, and only 2 came from `Power` or `Heat Dissipation` failures.

### 5. Future Improvements (Given More Time)
1. **Gradient Boosting Comparison:** Benchmark `HistGradientBoostingClassifier` or `LightGBM` against Random Forest using identical 5-fold PR-AUC validation.
2. **Cost-Sensitive Thresholding:** Optimize the decision threshold using actual financial costs for unplanned downtime vs. preventive inspection.
3. **Probability Calibration:** Apply `CalibratedClassifierCV` to correct probability distortion introduced by `class_weight="balanced"`.
4. **Label Auditing & Multi-Class Diagnosis:** Review the 27 conflicting `Target` / `Failure Type` records and extend the model to multi-class classification to predict the specific failure mode.

---

## AI Task 2: Model Evaluation & Diagnostic Audit (`Task_2/AI_Task_2_Model_Evaluation.ipynb`)

* **What Was Wrong in the Original Notebook:** `feature_4` was an exact copy of `target` (`corr = 1.0000`), causing direct target leakage (`1.0000` test accuracy), while `feature_1`, `feature_2`, and `feature_3` were pure random Gaussian noise under a 98:2 class imbalance.
* **Changes Applied:** Removed leaked `feature_4`, applied stratified splitting (`stratify=y`) and 5-fold Stratified Cross-Validation, regularized the Random Forest (`max_depth=5`, `class_weight="balanced"`), and evaluated using ROC-AUC, PR-AUC, F1, and Confusion Matrix instead of accuracy.
* **Verified Leak-Free Results:** Test ROC-AUC = `0.4788`, Test PR-AUC = `0.0214`, Test F1 = `0.0312` (Accuracy = `0.8450` vs. Dummy `0.9800` due to `class_weight="balanced"` flagging 168 positives), proving the features contain no predictive signal and that domain feature collection is required before deployment.
