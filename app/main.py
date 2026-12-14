"""FastAPI service exposing the trained ML models with validated inputs and a small web UI."""
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
import threading
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train_all  # noqa: E402

ART = train_all.ART
log = logging.getLogger("ml-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
STATE: dict = {}
Level = Literal["Low", "Medium", "High"]


_LOCK = threading.Lock()


def load_artifacts():
    if not (ART / "metadata.json").exists():
        log.info("artifacts missing -> training (cold start)")
        train_all.main()
    STATE["meta"] = json.loads((ART / "metadata.json").read_text())
    for name in ["student", "churn", "spam", "segments", "house"]:
        # Only load pickles this service created itself (never user-supplied files): pickle can execute code.
        STATE[name] = joblib.load(ART / f"{name}.joblib")


def ensure_loaded():
    """Load models on first use. Works on serverless hosts that never run lifespan/startup events."""
    if "meta" in STATE:
        return
    with _LOCK:
        if "meta" not in STATE:
            load_artifacts()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_loaded()      # eager on normal servers; lazy fallback covers serverless
    yield


app = FastAPI(title="RETEC ML Projects API", version="1.0.0", lifespan=lifespan,
              description="Educational ML demos. Predictions are estimates and can be wrong.")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Safe operational logging only: path, status, latency. Request bodies/inputs are never logged."""
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s in %.1f ms", request.method, request.url.path, response.status_code, (time.perf_counter() - t0) * 1000)
    return response


def out_of_range(model: str, values: dict) -> list[str]:
    """Warn when an input lies outside the range the model was trained on (extrapolation risk)."""
    warns = []
    for feat, (lo, hi) in STATE["meta"]["models"][model].get("train_ranges", {}).items():
        v = values.get(feat)
        if v is not None and not (lo <= v <= hi):
            warns.append(f"{feat}={v} is outside the training range [{lo:g}, {hi:g}]; the prediction may be unreliable.")
    return warns


# ---------------- schemas (validation = the API's first line of defence) ----------------
class StudentIn(BaseModel):
    Hours_Studied: float = Field(ge=0, le=80, description="hours studied per week")
    Attendance: float = Field(ge=0, le=100, description="attendance percent")
    Previous_Scores: float = Field(ge=0, le=100)
    Tutoring_Sessions: int = Field(ge=0, le=20)
    Sleep_Hours: float = Field(ge=2, le=14)
    Physical_Activity: float = Field(ge=0, le=14, description="hours per week")
    Parental_Involvement: Level
    Access_to_Resources: Level
    Motivation_Level: Level


class ChurnIn(BaseModel):
    tenure: int = Field(ge=0, le=100, description="months with the company")
    MonthlyCharges: float = Field(ge=0, le=500)
    SeniorCitizen: Literal[0, 1]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    TechSupport: Literal["No", "Yes", "No internet service"]
    OnlineSecurity: Literal["No", "Yes", "No internet service"]
    PaperlessBilling: Literal["Yes", "No"]


class SpamIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class SegmentIn(BaseModel):
    Age: int = Field(ge=13, le=100)
    Annual_Income_k: float = Field(ge=0, le=1000, description="annual income in thousands")
    Spending_Score: float = Field(ge=1, le=100)


class HouseIn(BaseModel):
    GrLivArea: float = Field(ge=200, le=10000, description="living area, sq ft")
    OverallQual: int = Field(ge=1, le=10)
    YearBuilt: int = Field(ge=1800, le=2030)
    TotalBsmtSF: float = Field(ge=0, le=6000)
    LotArea: float = Field(ge=500, le=100000)
    MSZoning: Literal["RH", "RM", "RL", "FV", "C"]


# ---------------- endpoints ----------------
api = APIRouter(dependencies=[Depends(ensure_loaded)])
@api.get("/health")
def health():
    return {"status": "ok", "models": [k for k in STATE if k != "meta"], "sklearn": STATE["meta"]["sklearn_version"]}


@api.get("/models")
def models():
    return STATE["meta"]["models"]


@api.post("/predict/student")
def predict_student(x: StudentIn):
    row = pd.DataFrame([x.model_dump()])
    pred = float(np.clip(STATE["student"].predict(row)[0], 0, 100))
    half = STATE["meta"]["models"]["student"]["interval_90_halfwidth"]
    return {"predicted_score": round(pred, 1), "interval_90": [round(max(0, pred - half), 1), round(min(100, pred + half), 1)],
            "warnings": out_of_range("student", x.model_dump()),
            "note": "Estimate only. The interval is an average-case width; a few students are missed by much more. Not an educational decision."}


@api.post("/predict/churn")
def predict_churn(x: ChurnIn):
    p = float(STATE["churn"].predict_proba(pd.DataFrame([x.model_dump()]))[0, 1])
    thr = STATE["meta"]["models"]["churn"]["threshold"]
    return {"churn_probability": round(p, 3), "flag_for_retention_offer": p >= thr, "threshold": round(thr, 3),
            "warnings": out_of_range("churn", x.model_dump()),
            "note": "Risk estimate, not certainty. Threshold comes from assumed costs (see /models)."}


@api.post("/predict/spam")
def predict_spam(x: SpamIn):
    p = float(STATE["spam"].predict_proba([x.text])[0, 1])
    thr = STATE["meta"]["models"]["spam"]["threshold"]
    return {"label": "spam" if p >= thr else "ham", "spam_probability": round(p, 3),
            "note": "Classifications can be wrong; obfuscated spam (e.g. 'fr33 pr1ze') is often missed."}


@api.post("/predict/segment")
def predict_segment(x: SegmentIn):
    row = pd.DataFrame([{"Age": x.Age, "Annual Income (k$)": x.Annual_Income_k, "Spending Score (1-100)": x.Spending_Score}])
    c = int(STATE["segments"].predict(row)[0])
    rng_warn = out_of_range("segments", {"Age": x.Age, "Annual Income (k$)": x.Annual_Income_k, "Spending Score (1-100)": x.Spending_Score})
    return {"cluster": c, "profile": STATE["meta"]["models"]["segments"]["profiles"][str(c)], "warnings": rng_warn}


@api.post("/predict/house")
def predict_house(x: HouseIn):
    pred = float(max(0.0, STATE["house"].predict(pd.DataFrame([x.model_dump()]))[0]))
    half = STATE["meta"]["models"]["house"]["interval_90_halfwidth"]
    return {"estimated_price": round(pred), "interval_90": [round(max(0, pred - half)), round(pred + half)],
            "warnings": out_of_range("house", x.model_dump()) + ["DEMO: trained on synthetic data; not a valuation."]}


app.include_router(api)
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")
