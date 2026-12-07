# Expected Goals (xG) Prediction & Model Comparison

A machine learning project that predicts the probability of a football shot resulting in a goal (`is_goal`) using 8,118 historical shots, comparing three different model families to see which one generalizes best without overfitting.

## Why This Project?
In football analytics, Expected Goals (xG) measures the quality of a scoring chance on a scale from `0` to `1`. Instead of just predicting a hard `0` (miss) or `1` (goal), an xG model needs to output **well-calibrated probabilities**. Because of that, I evaluated models primarily using **Log-Loss** and **Brier Score**, alongside **ROC-AUC** to measure how well they rank high-danger chances above low-percentage shots.

## What I Did
- **Feature Engineering:** Converted raw `(x, y)` pitch coordinates into two football-specific geometric features:
  - `distance`: Distance from the shot location to the center of the goal `(100, 50)`.
  - `angle`: The shooting angle open between the two goalposts (`y = 44.6` and `y = 55.4`).
  - Also cleaned and encoded situational tags (`BigChance`, `OneOnOne`, `FirstTouch`, `Head`, `Zone`, `period`, etc.).
- **Preventing Data Leakage:**
  - Used an 80/20 stratified `train_test_split` (`random_state=99`) and kept `X_test` completely untouched until final evaluation.
  - Wrapped `ColumnTransformer` (`StandardScaler` on continuous spatial features `['x', 'y', 'distance', 'angle']`) inside `scikit-learn` `Pipeline` objects so scaling means and standard deviations were computed strictly inside each cross-validation fold.
- **Models Compared (Tuned via 5-Fold `GridSearchCV` on `neg_log_loss`):**
  1. `LogisticRegression` (unregularized linear baseline)
  2. `HistGradientBoostingClassifier` (tuned `max_iter`, `learning_rate`, and `max_leaf_nodes`)
  3. `MLPClassifier` (2-layer neural network with `early_stopping=True`, tuned `hidden_layer_sizes` and $L_2$ regularization `alpha`)

## Results on Held-Out Test Set (`X_test`)

| Model | 5-Fold CV Log-Loss | Test Log-Loss ↓ | Test Brier Score ↓ | Test ROC-AUC ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | 0.2814 | **0.2892** | **0.0841** | **0.8102** |
| **LogisticRegression** | **0.2775** | 0.2905 | 0.0842 | 0.8031 |
| **MLPClassifier** | 0.2836 | 0.3227 | 0.0932 | 0.7501 |

## Key Takeaways
- **Gradient Boosting vs. Logistic Regression was basically a tie:** `HistGradientBoosting` edged out `LogisticRegression` on the test set (`0.2892` vs. `0.2905` log-loss, `0.8102` vs. `0.8031` ROC-AUC), while `LogisticRegression` slightly won in 5-fold cross-validation (`0.2775` vs. `0.2814`). Because goal probability reduces smoothly with distance and angle, a simple linear log-odds model captures almost all of the signal, while boosted trees pick up a small edge from non-linear cutoffs.
- **Neural networks struggle on smaller tabular datasets:** With only ~6,494 training shots (~715 actual goals)—and `early_stopping=True` holding out another 10%—`MLPClassifier` overfit/underperformed (`0.3227` log-loss, `0.7501` ROC-AUC) compared to both tree boosting and logistic regression.
- **Data ceiling without tracking features:** Without defender positions, goalkeeper location, or shot speed, basic event-level features hit a natural error floor. Improving further would require richer features rather than more complex algorithms.

## Files in This Repo
- `shots.csv` — Dataset of 8,118 football shots (sourced from: https://github.com/aritrartira/Football-Shots-Dataset-for-xG-models)
- `main.py` — End-to-end data cleaning, feature engineering, `Pipeline` + `GridSearchCV` training, and final test evaluation.
- `requirements.txt` — Required Python packages (`numpy`, `pandas`, `scikit-learn`).

## How to Run
```bash
pip install -r requirements.txt
python main.py