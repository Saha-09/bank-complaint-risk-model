"""Bank complaint risk model.

Question: when a complaint arrives, how likely is it to end in customer relief
(money back or a non-monetary fix)? High-risk complaints can be reviewed first.

Data: CFPB Consumer Complaint Database, CSV export placed in the data folder.
Run:  .venv\\Scripts\\python.exe run_analysis.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42

# 1. Load
files = sorted((HERE / "data").glob("*.csv"), key=lambda p: p.stat().st_size)
if not files:
    raise SystemExit("No CSV found in the data folder.")
df = pd.read_csv(files[-1], low_memory=False)
df.columns = [c.strip().lower() for c in df.columns]
print(f"Loaded {len(df):,} rows from {files[-1].name}")

# 2. Clean
raw_rows = len(df)
df = df.drop_duplicates(subset="complaint id")
df["date received"] = pd.to_datetime(df["date received"], format="mixed")
response = "company response to consumer"
closed = ["Closed with explanation", "Closed with monetary relief",
          "Closed with non-monetary relief", "Closed without relief", "Closed"]
df = df[df[response].isin(closed)].copy()
df["relief"] = df[response].isin(
    ["Closed with monetary relief", "Closed with non-monetary relief"]).astype(int)

# Only fields known when the complaint ARRIVES (anything later would leak the answer)
categorical = ["sub-product", "issue", "sub-issue", "company", "state", "submitted via", "tags"]
df[categorical] = df[categorical].fillna("Missing").astype(str)
df["month"] = df["date received"].dt.month.astype(str)
df["weekday"] = df["date received"].dt.day_name()
features = categorical + ["month", "weekday"]
print(f"After cleaning: {len(df):,} rows ({raw_rows - len(df):,} removed), "
      f"relief rate {df['relief'].mean():.1%}")

# 3. Out-of-time split: learn from the past, test on the newest quarter
df = df.sort_values("date received")
test_start = df["date received"].max() - pd.DateOffset(months=3)
valid_start = test_start - pd.DateOffset(months=2)
fit = df[df["date received"] < valid_start]
valid = df[(df["date received"] >= valid_start) & (df["date received"] < test_start)]
test = df[df["date received"] >= test_start]
print(f"Train {len(fit):,} | Validation {len(valid):,} | Test {len(test):,} "
      f"(test from {test_start:%d %b %Y})")
features.remove("month")  # test months never appear in training


def make_pipeline(model):
    encode = ColumnTransformer([("cat", OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=50), features)])
    return Pipeline([("encode", encode), ("model", model)])


models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree (CART)": DecisionTreeClassifier(max_depth=8, min_samples_leaf=100,
                                                   random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                            n_jobs=-1, random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, random_state=SEED),
    "Neural Network (ANN)": MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01,
                                          early_stopping=True, random_state=SEED),
}

# 4. Fit, choose the cut-off on validation data, score the test quarter
rows, fitted, scores, cutoffs = [], {}, {}, {}
for name, model in models.items():
    print("Training", name)
    pipe = make_pipeline(model).fit(fit[features], fit["relief"])
    p_valid = pipe.predict_proba(valid[features])[:, 1]
    grid = np.arange(0.05, 0.60, 0.01)
    cut = grid[np.argmax([f1_score(valid["relief"], p_valid >= t) for t in grid])]
    p_train = pipe.predict_proba(fit[features])[:, 1]
    p = pipe.predict_proba(test[features])[:, 1]
    pred = (p >= cut).astype(int)
    y = test["relief"].to_numpy()
    top = np.argsort(-p)[: len(p) // 10]
    rows.append({
        "Model": name,
        "Validation AUC": roc_auc_score(valid["relief"], p_valid),
        "Train AUC": roc_auc_score(fit["relief"], p_train),
        "Test AUC": roc_auc_score(y, p),
        "Cut-off": cut,
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "Top 10% hit rate": y[top].mean(),
        "Top 10% lift": y[top].mean() / y.mean(),
    })
    fitted[name], scores[name], cutoffs[name] = pipe, p, cut

results = pd.DataFrame(rows).sort_values("Validation AUC", ascending=False)
results.round(3).to_csv(OUT / "model_comparison.csv", index=False)
print("\n" + results.round(3).to_string(index=False))
best = results.iloc[0]["Model"]  # picked on validation, never on test
y = test["relief"].to_numpy()
print(f"\nChosen model (highest validation AUC): {best}")
print(f"Test relief rate (baseline): {y.mean():.1%}")
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y, scores[best] >= cutoffs[best]))

# 5. ROC curves
plt.figure(figsize=(7, 6))
for name, p in scores.items():
    fpr, tpr, _ = roc_curve(y, p)
    plt.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves on the test quarter")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "roc_curves.png", dpi=150)
plt.close()

# 6. What drives the chosen model
imp = permutation_importance(fitted[best], test[features], y, scoring="roc_auc",
                             n_repeats=5, random_state=SEED)
drivers = pd.Series(imp.importances_mean, index=features).sort_values()
drivers.plot.barh(figsize=(7, 4), title=f"Drop in AUC when a field is shuffled ({best})")
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=150)
plt.close()
drivers.sort_values(ascending=False).round(4).to_csv(OUT / "feature_importance.csv",
                                                     header=["auc_drop"])

# 7. Decile table (how much relief sits in the highest-risk complaints)
ranked = pd.DataFrame({"score": scores[best], "relief": y}).sort_values("score", ascending=False)
ranked["decile"] = np.arange(len(ranked)) * 10 // len(ranked) + 1
deciles = ranked.groupby("decile")["relief"].agg(complaints="size", relief_cases="sum",
                                                 relief_rate="mean")
deciles["cumulative_capture"] = deciles["relief_cases"].cumsum() / deciles["relief_cases"].sum()
deciles.round(3).to_csv(OUT / "decile_table.csv")
print("\n" + deciles.round(3).to_string())

# 8. Model monitoring: Population Stability Index of scores (validation vs test)
base = fitted[best].predict_proba(valid[features])[:, 1]
edges = np.quantile(base, np.linspace(0, 1, 11))
edges[0], edges[-1] = -np.inf, np.inf
edges = np.unique(edges)
a = np.clip(np.histogram(base, edges)[0] / len(base), 1e-6, None)
b = np.clip(np.histogram(scores[best], edges)[0] / len(test), 1e-6, None)
psi = float(np.sum((b - a) * np.log(b / a)))
print(f"\nPSI = {psi:.3f}  (<0.10 stable, 0.10-0.25 watch, >0.25 investigate)")

# 9. Readable tree rules and a scored file for Excel PivotTables
tree = fitted["Decision Tree (CART)"]
(OUT / "tree_rules.txt").write_text(export_text(
    tree["model"], max_depth=3,
    feature_names=list(tree["encode"].get_feature_names_out())), encoding="utf-8")
scored = test[["complaint id", "date received", "company", "sub-product", "issue",
               "state", "relief"]].copy()
scored["risk_score"] = scores[best].round(4)
scored["risk_band"] = pd.qcut(scored["risk_score"].rank(method="first"), [0, 0.7, 0.9, 1],
                              labels=["Low", "Medium", "High"])
scored.to_csv(OUT / "scored_test_complaints.csv", index=False)
print(f"\nDone. Files are in {OUT}")
