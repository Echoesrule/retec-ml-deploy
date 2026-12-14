"""Train the deployable models and write artifacts + metadata.

Usage:  python train_all.py            (writes ./artifacts/*.joblib and ./artifacts/metadata.json)
The API calls this automatically on first start if artifacts are missing, so the pickles are always
created with the scikit-learn version that will load them.
"""
import json, os, sys, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401  (kept for experiments)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DATA_DIR", BASE / "data"))
# Serverless hosts (Vercel) have a read-only filesystem except /tmp, so artifacts are trained there on cold start.
ART = Path(os.environ.get("ARTIFACT_DIR") or ("/tmp/artifacts" if os.environ.get("VERCEL") else BASE / "artifacts"))
SEED = 42

STUDENT_NUM = ["Hours_Studied", "Attendance", "Previous_Scores", "Tutoring_Sessions", "Sleep_Hours", "Physical_Activity"]
STUDENT_CAT = ["Parental_Involvement", "Access_to_Resources", "Motivation_Level"]
CHURN_NUM = ["tenure", "MonthlyCharges", "SeniorCitizen"]
CHURN_CAT = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling"]
HOUSE_NUM = ["GrLivArea", "OverallQual", "YearBuilt", "TotalBsmtSF", "LotArea"]
HOUSE_CAT = ["MSZoning"]
CHURN_COST_FN, CHURN_COST_FP = 300, 30   # ASSUMPTIONS: replace with real business costs


def _pre(num, cat):
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])


def _ranges(df, cols):
    return {c: [float(df[c].min()), float(df[c].max())] for c in cols}


def _conformal_halfwidth(pipe, X_train, y_train, alpha=0.10):
    Xf, Xc, yf, yc = train_test_split(X_train, y_train, test_size=0.25, random_state=0)
    from sklearn.base import clone
    m = clone(pipe).fit(Xf, yf)
    res = np.abs(yc - m.predict(Xc))
    level = min(1.0, np.ceil((len(res) + 1) * (1 - alpha)) / len(res))
    return float(np.quantile(res, level))


def train_student():
    df = pd.read_csv(DATA / "StudentPerformanceFactors.csv")
    df = df[df.Exam_Score <= 100]                       # one impossible label (101) removed
    X, y = df[STUDENT_NUM + STUDENT_CAT], df["Exam_Score"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    pipe = Pipeline([("prep", _pre(STUDENT_NUM, STUDENT_CAT)), ("model", Ridge(alpha=10.0))])
    half = _conformal_halfwidth(pipe, Xtr, ytr)
    pipe.fit(Xtr, ytr); p = pipe.predict(Xte)
    joblib.dump(pipe, ART / "student.joblib")
    return {"task": "regression", "model": "Ridge(alpha=10) on 9 features",
            "metrics_holdout": {"MAE": float(mean_absolute_error(yte, p)), "RMSE": float(np.sqrt(mean_squared_error(yte, p))), "R2": float(r2_score(yte, p))},
            "interval_90_halfwidth": half, "train_ranges": _ranges(Xtr, STUDENT_NUM), "n_train": int(len(Xtr)),
            "limits": "Estimate of an exam score, NOT an educational decision. Associations, not causes. Large misses exist for a few students."}


def train_churn():
    df = pd.read_csv(DATA / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    y = (df.Churn == "Yes").astype(int); X = df[CHURN_NUM + CHURN_CAT]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pipe = Pipeline([("prep", _pre(CHURN_NUM, CHURN_CAT)), ("model", LogisticRegression(max_iter=2000))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    grid = np.linspace(0.02, 0.9, 89)
    def cost(t):
        pred = oof >= t
        return (CHURN_COST_FN * ((~pred) & (ytr.values == 1)).sum() + CHURN_COST_FP * (pred & (ytr.values == 0)).sum()) / len(ytr)
    t_star = float(grid[np.argmin([cost(t) for t in grid])])
    pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]
    joblib.dump(pipe, ART / "churn.joblib")
    return {"task": "binary classification", "model": "LogisticRegression on 9 features",
            "metrics_holdout": {"ROC_AUC": float(roc_auc_score(yte, p)), "PR_AUC": float(average_precision_score(yte, p)), "base_rate": float(yte.mean())},
            "threshold": t_star, "cost_assumptions": {"missed_churner": CHURN_COST_FN, "unneeded_offer": CHURN_COST_FP},
            "train_ranges": _ranges(Xtr, ["tenure", "MonthlyCharges"]),
            "limits": "Risk score, not certainty. Threshold depends on assumed costs; replace them with real business values."}


def train_spam():
    df = pd.read_csv(DATA / "spam.csv", encoding="latin-1")[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    df = df.drop_duplicates("text"); y = (df.label == "spam").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(df.text, y, test_size=0.2, stratify=y, random_state=SEED)
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3)
    pipe = make_pipeline(make_union(word, char), LogisticRegression(C=10, max_iter=1000, class_weight="balanced"))
    pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]; pred = (p >= 0.5).astype(int)
    joblib.dump(pipe, ART / "spam.joblib")
    return {"task": "text classification", "model": "word+char TF-IDF + LogisticRegression",
            "metrics_holdout": {"precision": float(precision_score(yte, pred)), "recall": float(recall_score(yte, pred)),
                                "F1": float(f1_score(yte, pred)), "PR_AUC": float(average_precision_score(yte, p))},
            "threshold": 0.5,
            "limits": "Can be wrong; weak against obfuscated spam (e.g. 'fr33 pr1ze'). Trained on a small English SMS corpus."}


def _seg_name(c):
    age, inc, sp = c
    inc_t = "High income" if inc >= 70 else "Low income" if inc <= 45 else "Mid income"
    sp_t = "high spend" if sp >= 60 else "low spend" if sp <= 40 else "mid spend"
    age_t = "older" if age >= 45 else "young" if age <= 30 else "middle-aged"
    return f"{inc_t}, {sp_t} ({age_t})"


def train_segments(k=5):
    df = pd.read_csv(DATA / "Mall_Customers.csv")
    feats = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    pipe = Pipeline([("scale", StandardScaler()), ("km", KMeans(k, n_init=10, random_state=SEED))]).fit(df[feats])
    df["cluster"] = pipe.predict(df[feats])
    prof = df.groupby("cluster")[feats].mean().round(1)
    profiles = {int(c): {"name": _seg_name(tuple(r.values)), "n": int((df.cluster == c).sum()), "age": float(r.iloc[0]),
                         "income_k": float(r.iloc[1]), "spending_score": float(r.iloc[2])} for c, r in prof.iterrows()}
    joblib.dump(pipe, ART / "segments.joblib")
    return {"task": "clustering", "model": f"StandardScaler + KMeans(k={k})", "profiles": profiles,
            "train_ranges": _ranges(df, feats),
            "limits": "Descriptive segments from 200 customers; k is a modelling choice (silhouette is flat for k=5..10)."}


def train_house():
    df = pd.read_csv(DATA / "house_train_synthetic.csv")
    X, y = df[HOUSE_NUM + HOUSE_CAT], df["SalePrice"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    pipe = Pipeline([("prep", _pre(HOUSE_NUM, HOUSE_CAT)), ("model", Ridge(alpha=1.0))])
    half = _conformal_halfwidth(pipe, Xtr, ytr)
    pipe.fit(Xtr, ytr); p = pipe.predict(Xte)
    joblib.dump(pipe, ART / "house.joblib")
    return {"task": "regression", "model": "Ridge on 6 features",
            "metrics_holdout": {"MAE": float(mean_absolute_error(yte, p)), "RMSE": float(np.sqrt(mean_squared_error(yte, p))), "R2": float(r2_score(yte, p))},
            "interval_90_halfwidth": half, "train_ranges": _ranges(Xtr, HOUSE_NUM),
            "limits": "DEMO ONLY: trained on a SYNTHETIC 800-row dataset, not real market data. Not a valuation."}


def main():
    ART.mkdir(parents=True, exist_ok=True)
    meta = {"trained_at_unix": int(time.time()), "sklearn_version": sklearn.__version__, "models": {}}
    for name, fn in [("student", train_student), ("churn", train_churn), ("spam", train_spam), ("segments", train_segments), ("house", train_house)]:
        t0 = time.time(); meta["models"][name] = fn(); print(f"trained {name:9s} in {time.time() - t0:5.1f}s", file=sys.stderr)
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    main()
