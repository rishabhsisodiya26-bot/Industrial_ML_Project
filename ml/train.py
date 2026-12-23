"""Train and compare bearing-fault classifiers. Run: python ml/train.py"""
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "bearings"
LABELS = ["bearings", "wpump", "radiator", "exvalve", "acmotor"]

df = pd.read_csv("data/raw/air_compressor.csv", encoding="utf-8-sig")
X = df.drop(columns=["id", *LABELS])  # drop id and all labels to avoid leakage
y = (df[TARGET] != "Ok").astype(int)
models = {
    "majority": DummyClassifier(),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random_forest": RandomForestClassifier(300, class_weight="balanced", random_state=42),
}
splits = {"shuffled_5fold": StratifiedKFold(5, shuffle=True, random_state=42),
          "contiguous_5block": KFold(5)}  # neighbouring rows stay together
out = {"rows": len(df), "positives": int(y.sum()), "results": {}}
for split, cv in splits.items():
    for name, model in models.items():
        p = cross_val_predict(model, X, y, cv=cv)
        out["results"][f"{split}/{name}"] = {
            "f1": round(f1_score(y, p, zero_division=0), 3),
            "recall": round(recall_score(y, p, zero_division=0), 3)}
Path("reports").mkdir(parents=True, exist_ok=True)
with open("reports/ml_metrics.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out))

# ---- final model for the risk tool: logistic regression (beat random forest on contiguous blocks) ----
import hashlib
import joblib

art = Path("ml/artifacts")
art.mkdir(parents=True, exist_ok=True)
final = models["logistic"].fit(X, y)
joblib.dump(final, art / "bearing_lr.joblib")
digest = hashlib.sha1((art / "bearing_lr.joblib").read_bytes()).hexdigest()[:8]
with open(art / "feature_info.json", "w", encoding="utf-8") as f:
    json.dump({"features": list(X.columns), "ranges": {c: [float(X[c].min()), float(X[c].max())] for c in X},
               "target": "bearings != Ok", "version": f"bearing_lr-{digest}", "rows": len(df),
               "cv_f1_contiguous": out["results"]["contiguous_5block/logistic"]["f1"],
               "cv_f1_shuffled": out["results"]["shuffled_5fold/logistic"]["f1"]}, f, indent=2)
