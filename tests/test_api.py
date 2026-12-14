import os, sys, tempfile
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ARTIFACT_DIR", tempfile.mkdtemp())   # tests train into a temp dir
from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


STUDENT = dict(Hours_Studied=20, Attendance=85, Previous_Scores=75, Tutoring_Sessions=1, Sleep_Hours=7, Physical_Activity=3,
               Parental_Involvement="Medium", Access_to_Resources="Medium", Motivation_Level="Medium")
CHURN = dict(tenure=3, MonthlyCharges=90, SeniorCitizen=0, Contract="Month-to-month", InternetService="Fiber optic",
             PaymentMethod="Electronic check", TechSupport="No", OnlineSecurity="No", PaperlessBilling="Yes")


def test_health_and_models(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and "student" in j["models"]
    m = client.get("/models").json()
    assert m["student"]["metrics_holdout"]["R2"] > 0.5 and m["churn"]["metrics_holdout"]["ROC_AUC"] > 0.75


def test_student_ok_and_monotonic(client):
    low = client.post("/predict/student", json={**STUDENT, "Hours_Studied": 5, "Attendance": 65}).json()["predicted_score"]
    high = client.post("/predict/student", json={**STUDENT, "Hours_Studied": 35, "Attendance": 98}).json()["predicted_score"]
    assert 0 <= low < high <= 100


def test_student_interval_and_range_warning(client):
    r = client.post("/predict/student", json={**STUDENT, "Hours_Studied": 70}).json()   # valid but outside training range (max 44)
    lo, hi = r["interval_90"]
    assert lo <= r["predicted_score"] <= hi
    assert any("outside the training range" in w for w in r["warnings"])


@pytest.mark.parametrize("bad", [{"Attendance": 140}, {"Hours_Studied": -1}, {"Motivation_Level": "Huge"}, {"Sleep_Hours": "x"}])
def test_student_validation(client, bad):
    assert client.post("/predict/student", json={**STUDENT, **bad}).status_code == 422


def test_student_missing_field(client):
    body = dict(STUDENT); body.pop("Attendance")
    assert client.post("/predict/student", json=body).status_code == 422


def test_churn_risk_ordering(client):
    risky = client.post("/predict/churn", json=CHURN).json()
    safe = client.post("/predict/churn", json={**CHURN, "tenure": 60, "Contract": "Two year", "MonthlyCharges": 40, "InternetService": "DSL", "TechSupport": "Yes", "OnlineSecurity": "Yes"}).json()
    assert 0 <= safe["churn_probability"] < risky["churn_probability"] <= 1
    assert isinstance(risky["flag_for_retention_offer"], bool)


def test_churn_validation(client):
    assert client.post("/predict/churn", json={**CHURN, "Contract": "Weekly"}).status_code == 422
    assert client.post("/predict/churn", json={**CHURN, "SeniorCitizen": 2}).status_code == 422


def test_spam(client):
    spam = client.post("/predict/spam", json={"text": "WINNER!! You have won a FREE prize. Call 09061701461 now to claim your cash"}).json()
    ham = client.post("/predict/spam", json={"text": "Are we still meeting at 5pm tomorrow?"}).json()
    assert spam["label"] == "spam" and ham["label"] == "ham" and spam["spam_probability"] > ham["spam_probability"]


def test_spam_validation(client):
    assert client.post("/predict/spam", json={"text": ""}).status_code == 422
    assert client.post("/predict/spam", json={"text": "x" * 2001}).status_code == 422


def test_segment_consistent(client):
    a = client.post("/predict/segment", json={"Age": 30, "Annual_Income_k": 80, "Spending_Score": 70}).json()
    b = client.post("/predict/segment", json={"Age": 30, "Annual_Income_k": 80, "Spending_Score": 70}).json()
    assert a["cluster"] == b["cluster"] and "name" in a["profile"]


def test_house_demo_warning(client):
    r = client.post("/predict/house", json=dict(GrLivArea=1800, OverallQual=3, YearBuilt=1995, TotalBsmtSF=800, LotArea=5000, MSZoning="RL")).json()
    assert r["estimated_price"] > 0 and any("synthetic" in w.lower() for w in r["warnings"])


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "ML Projects" in r.text
