import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# 1. Data loading and cleanup
df = pd.read_csv("xg-prediction-model/shots.csv")

fix_cols = [
    "Assisted", "IndividualPlay", "RegularPlay", "LeftFoot", "RightFoot",
    "FromCorner", "FirstTouch", "Head", "BigChance", "SetPiece", "Volley",
    "FastBreak", "ThrowinSetPiece", "Penalty", "OneOnOne", "KeyPass",
    "DirectFreekick", "OtherBodyPart", "DirectCorner", "OwnGoal"
]

df[fix_cols] = df[fix_cols].fillna(False).astype(int)
df["is_goal"] = df["is_goal"].astype(int)
df = pd.get_dummies(df, columns=["Zone", "period"], drop_first=True, dtype=int)

# Shot features (pitch coordinates: goal center at x=100, y=50 & posts at y=44.6 and 55.4)
dx = 100 - df["x"]
dy = 50 - df["y"]
df["distance"] = np.sqrt(dx**2 + dy**2)

angle_1 = np.arctan2(55.4 - df["y"], dx)
angle_2 = np.arctan2(44.6 - df["y"], dx)
df["angle"] = np.abs(angle_1 - angle_2)


# 2. Test Split
X = df.drop(columns=["is_goal"])
y = df["is_goal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=99, stratify=y
)

num_cols = ["x", "y", "distance", "angle"]
preprocessor = ColumnTransformer(
    transformers=[("num", StandardScaler(), num_cols)],
    remainder="passthrough"
)


# 3. Model Training (using 5-fold CV)

# Baseline: Unregularized Logistic Regression
log_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", LogisticRegression(C=np.inf, max_iter=1000))
])
log_cv_loss = -cross_val_score(
    log_pipe, X_train, y_train, cv=5, scoring="neg_log_loss"
).mean()
log_pipe.fit(X_train, y_train)

# Model 2: Histogram-Based Gradient Boosting
hgb_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", HistGradientBoostingClassifier(loss="log_loss", random_state=99))
])
hgb_param_grid = {
    "clf__max_iter": [100, 200],
    "clf__learning_rate": [0.03, 0.05, 0.1],
    "clf__max_leaf_nodes": [8, 15, 31]
}
hgb_grid = GridSearchCV(
    estimator=hgb_pipe,
    param_grid=hgb_param_grid,
    scoring="neg_log_loss",
    cv=5,
    n_jobs=-1
)
hgb_grid.fit(X_train, y_train)

# Model 3: Multi-Layer Perceptron (Neural Network)
mlp_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", MLPClassifier(max_iter=500, random_state=99, early_stopping=True))
])
mlp_param_grid = {
    "clf__hidden_layer_sizes": [(32,), (64, 32)],
    "clf__alpha": [1, 1e-1, 1e-2, 1e-3]
}
mlp_grid = GridSearchCV(
    estimator=mlp_pipe,
    param_grid=mlp_param_grid,
    scoring="neg_log_loss",
    cv=5,
    n_jobs=-1
)
mlp_grid.fit(X_train, y_train)

print(f"Best HGB Params: {hgb_grid.best_params_}")
print(f"Best MLP Params: {mlp_grid.best_params_}\n")


# 4. Evaluation on test set to compare models
models = {
    "LogisticRegression": (log_pipe, log_cv_loss),
    "HistGradientBoosting": (hgb_grid.best_estimator_, -hgb_grid.best_score_),
    "MLPClassifier": (mlp_grid.best_estimator_, -mlp_grid.best_score_),
}

results = []
for name, (model, cv_loss) in models.items():
    probs = model.predict_proba(X_test)[:, 1]
    results.append({
        "Model": name,
        "5Fold_CV_LogLoss": round(cv_loss, 4),
        "Test_LogLoss": round(log_loss(y_test, probs), 4),
        "Test_BrierScore": round(brier_score_loss(y_test, probs), 4),
        "Test_ROC_AUC": round(roc_auc_score(y_test, probs), 4),
    })

final_results = pd.DataFrame(results)
print(final_results.to_string(index=False))