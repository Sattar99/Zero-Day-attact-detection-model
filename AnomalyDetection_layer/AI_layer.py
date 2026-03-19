from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Load the pre-trained pipeline
MODEL_PATH = "best_email_anomaly_model.joblib"
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {e}")

app = FastAPI(
    title="Email Anomaly Detection API",
    description="A simple FastAPI service to detect anomalous emails based on pre-trained model",
    version="1.0.0"
)

class EmailFeatures(BaseModel):
    size: float = Field(..., description="Size of the email in bytes")
    attachments: int = Field(..., description="Number of attachments in the email")
    num_recipients: int = Field(..., description="Total number of recipients (To, CC, BCC)")
    hour: int = Field(..., ge=0, le=23, description="Hour of day when the email was sent (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    content: str = Field(..., description="Raw email content body as plain text")

class PredictionResponse(BaseModel):
    anomaly_label: int = Field(..., description="Predicted label: -1 indicates anomaly, 1 indicates normal")
    anomaly_score: float = Field(None, description="Optional anomaly score or probability")

@app.post("/predict", response_model=PredictionResponse)
def predict_email(features: EmailFeatures):
    # Convert input data to DataFrame for pipeline
    data = pd.DataFrame([features.dict()])

    try:
        # Predict label
        label = model.predict(data)[0]

        # Attempt to compute score if available
        score = None
        if hasattr(model, "predict_proba"):
            # for probabilistic classifiers
            proba = model.predict_proba(data)
            # take probability of the positive/normal class (assumed index 1)
            score = float(proba[0][1])
        elif hasattr(model, "decision_function"):
            # for some anomaly detectors
            score = float(model.decision_function(data)[0])

        return PredictionResponse(anomaly_label=int(label), anomaly_score=score)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
