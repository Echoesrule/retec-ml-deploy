FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Train at build time so the pickles are created by the exact scikit-learn version that will load them.
RUN python train_all.py && useradd -m app && chown -R app /srv
USER app
EXPOSE 7860
# Hosts like Render inject $PORT; Hugging Face Spaces uses 7860.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
