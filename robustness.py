"""Bootstrap 95% confidence intervals and a McNemar test on the test split (paper Section V-B).
Run:  python src/robustness.py   (after train_stage1.py and stage2_clkmeans.py)"""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from common import RESULTS, SEED

s = pd.read_csv(RESULTS / "stage1_test_predictions.csv")
y = s["label"].values
preds = {m: (s[f"proba_{m}"] >= 0.5).astype(int).values
         for m in ["Naive Bayes", "Decision Tree", "KNN", "Logistic Regression"]}
preds["Stacking Ensemble"] = s["stack_pred"].values
preds["CL-k-means (alone)"] = s["clk_label"].values
preds["Hybrid (proposed)"] = s["hybrid_pred"].values
rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(y), (2000, len(y)))
out = {}
for m, p in preds.items():
    acc = [accuracy_score(y[i], p[i]) for i in idx]
    f1 = [f1_score(y[i], p[i]) for i in idx]
    out[m] = {"accuracy": accuracy_score(y, p), "acc_ci95": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
              "f1": f1_score(y, p), "f1_ci95": [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))]}
    print(f"{m:22s} acc {out[m]['accuracy']:.4f} {out[m]['acc_ci95']}  f1 {out[m]['f1']:.4f} {out[m]['f1_ci95']}")
a = preds["Stacking Ensemble"] == y
b = preds["Logistic Regression"] == y
n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
p = binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0
out["mcnemar_stacking_vs_lr"] = {"stacking_right_lr_wrong": n01, "lr_right_stacking_wrong": n10, "p_value": p}
print("McNemar stacking vs LR:", n01, n10, "p =", round(p, 3))
json.dump(out, open(RESULTS / "robustness_results.json", "w"), indent=2)
