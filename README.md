# RETEC ML Projects — deployable API + UI

FastAPI service that serves five of the ML projects with **validated inputs**, **uncertainty/limits in every response**, and a small web UI.

| Endpoint | Model | Notes |
|---|---|---|
| `POST /predict/student` | Ridge regression | 90% interval (split-conformal), out-of-training-range warnings |
| `POST /predict/churn` | Logistic regression | probability + cost-based retention threshold (assumed costs, see `/models`) |
| `POST /predict/spam` | word+char TF-IDF + LogReg | can be fooled by obfuscated spam |
| `POST /predict/segment` | StandardScaler + KMeans (k=5) | descriptive segment profile |
| `POST /predict/house` | Ridge regression | **DEMO: synthetic data** |
| `GET /health`, `GET /models`, `GET /docs` | | health, metrics/limits per model, interactive API docs |

**Not deployed on purpose:** *loan default* (educational credit-risk model; unsafe to expose as a scoring service and the data here is synthetic with no decision value) and *job postings* (the text in this dataset carries no signal for the title; see that notebook's permutation test).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                                   # 15 tests, trains into a temp dir
uvicorn app.main:app --reload               # http://127.0.0.1:8000  (UI)  and  /docs
```
First start trains all models (a few seconds) into `./artifacts` using **your installed scikit-learn**, so there are no pickle-version mismatches. Delete `artifacts/` to retrain.

## Deploy (pick one)
**Vercel (serverless)**
1. Push this `deploy/` folder to a GitHub repo (or push the whole `ML-Projects` repo and set **Root Directory = `deploy`** when importing).
2. vercel.com -> *Add New -> Project* -> import the repo. The framework is detected as **FastAPI** from `requirements.txt`; the entrypoint `app/main.py` (variable `app`) is found automatically. Click *Deploy*.
3. Or with the CLI: `npm i -g vercel && cd deploy && vercel` (preview) then `vercel --prod`.

How it is adapted for Vercel:
- The filesystem is read-only except `/tmp`, so on a cold start the app trains the models (under a second of training plus library import time) into `/tmp/artifacts` and reuses them while the instance stays warm. Nothing needs to be committed or built.
- Models load lazily on the first request (serverless hosts may not run startup events).
- `.vercelignore` keeps tests, Docker and Render files out of the bundle. The installed dependencies measured about 390 MB locally, under Vercel's 500 MB Python limit but not by a huge margin, so avoid adding heavy packages.
- Expect the first request after idle time to be slower (cold start). Vercel's plan limits (duration, memory) change; check the current docs for your plan.

**Hugging Face Spaces (Docker)**
1. Create a new Space -> SDK **Docker**.
2. Push this folder to the Space repo. The Space's `README.md` must start with:
   ```
   ---
   title: RETEC ML Projects
   sdk: docker
   app_port: 7860
   ---
   ```
3. The Dockerfile trains at build time and serves on port 7860.

**Render**: push this folder to a GitHub repo -> *New + Blueprint* -> select the repo (`render.yaml` is included). Free instances sleep when idle, so the first request after a pause is slow.

**Any Docker host**: `docker build -t retec-ml . && docker run -p 7860:7860 retec-ml`

## Safety and quality notes
- Inputs are validated with Pydantic (types, ranges, allowed categories); invalid input returns HTTP 422.
- Requests are logged as method/path/status/latency only, never input values.
- Model files are created by this service itself; never load pickles from untrusted sources (pickle can execute code).
- Predictions are estimates, not decisions. Churn costs (300 / 30) are **assumptions**: edit `CHURN_COST_FN/FP` in `train_all.py`.
- Monitoring plan (stage 9 of the roadmap): watch the share of requests with out-of-range warnings (input drift), the churn/spam score distributions, and compare with true outcomes when labels arrive; retrain when drift or error exceeds your agreed limit.
