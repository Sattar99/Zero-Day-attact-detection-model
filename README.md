# Zero-Day Attack Detection Model

A two-layer machine learning system for detecting zero-day attacks, combining a **web application firewall (WAF) classifier** with an **email anomaly detection layer**, both served as FastAPI microservices.

## Architecture

**Layer 1 — WAF Classifier (`Waff/`)**
Detects malicious HTTP requests (e.g. SQL injection, XSS) using a Random Forest model trained on engineered URL/request features — things like special-character ratio, suspicious keyword scoring, parameter counts, and URL structure.

**Layer 2 — Email Anomaly Detection (`AnomalyDetection_layer/`)**
Flags anomalous emails based on features like size, attachment count, recipient count, and send-time patterns, using a pre-trained anomaly detection pipeline.

Both layers expose a `/predict` REST endpoint via FastAPI, so they can be plugged into a broader security monitoring pipeline independently or together.

## Tech stack

- **Language:** Python
- **ML:** scikit-learn (Random Forest, anomaly detection), `joblib` for model persistence
- **API:** FastAPI, Pydantic (request/response schemas), Uvicorn
- **Notebooks:** Jupyter (`AI-SecondLay.ipynb`, `Zenitsu.ipynb`) for training/experimentation

## Project structure

```
Zero-Day-attact-detection-model/
├── Waff/
│   ├── Zenitsu.ipynb                  # WAF model training/experimentation
│   └── ZeroDayWaffClassifier.py       # FastAPI service for the WAF classifier
└── AnomalyDetection_layer/
    ├── AI-SecondLay.ipynb             # Anomaly model training/experimentation
    ├── AI_layer.py                    # FastAPI service for email anomaly detection
    ├── best_email_anomaly_model.joblib
    └── best_email_anomaly_model_with_threshold.joblib
```

## Getting started

```bash
pip install fastapi uvicorn scikit-learn pandas joblib

# Run the WAF classifier service (expects random_forest_model.pkl and scaler.pkl alongside it)
uvicorn Waff.ZeroDayWaffClassifier:app --reload

# Run the email anomaly detection service
uvicorn AnomalyDetection_layer.AI_layer:app --reload
```

Each service exposes interactive API docs at `/docs` once running (e.g. `http://127.0.0.1:8000/docs`).

## Datasets

- **WAF layer:** [CSIC 2010 Web Application Attacks](https://www.kaggle.com/datasets/ispangler/csic-2010-web-application-attacks)
- **Anomaly detection layer:** [CERT Insider Threat Dataset](https://www.kaggle.com/datasets/nitishabharathi/cert-insider-threat/data)

## License

See [LICENSE](./LICENSE).
