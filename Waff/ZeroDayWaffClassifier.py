from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import uvicorn
import re
from urllib.parse import urlparse

# Load Random Forest model and scaler
model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")

# Initialize app
app = FastAPI(title="Zero Day Classifier (Random Forest)")

# Define input schema
class Features(BaseModel):
    Method: str
    host: str
    cookie: str
    Accept: str
    content_length: float
    content: str
    classification: str
    URL: str

# Feature engineering functions
def count_dot(url): return url.count('.')
def no_of_dir(url): return urlparse(url).path.count('/')
def count_http(url): return url.count('http')
def count_per(url): return url.count('%')
def count_ques(url): return url.count('?')
def count_hyphen(url): return url.count('-')
def count_equal(url): return url.count('=')
def url_length(url): return len(str(url))
def hostname_length(url): return len(urlparse(url).netloc)
def digit_count(url): return sum(1 for i in url if i.isnumeric())
def letter_count(url): return sum(1 for i in url if i.isalpha())
def count_special_characters(url): return len(re.sub(r'[a-zA-Z0-9\s]', '', url))
def number_of_parameters(url): return len(urlparse(url).query.split('&')) if urlparse(url).query else 0
def number_of_fragments(url): return len(urlparse(url).fragment.split('#')) - 1 if urlparse(url).fragment else 0
def is_encoded(url): return int('%' in url.lower())
def unusual_character_ratio(url):
    total = len(url)
    unusual = len(re.sub(r'[a-zA-Z0-9\s\-._]', '', url))
    return unusual / total if total > 0 else 0

def suspicious_words(url):
    score_map = {'error': 30, 'id': 10, 'SELECT': 50, 'DROP': 50, 'alert': 30,
                 'javascript': 20, 'cookie': 25, 'admin': 10, 'password': 15, 'login': 15,
                 'eval': 25, 'malware': 45, 'ransomware': 45, 'phishing': 45, 'trojan': 45}
    matches = re.findall(r'(?i)' + '|'.join(score_map.keys()), url)
    return sum(score_map.get(m.lower(), 0) for m in matches)

def encode_inputs(data: Features):
    url = data.URL
    return [
        count_dot(url),
        no_of_dir(url),
        count_http(url),
        count_per(url),
        count_ques(url),
        count_hyphen(url),
        count_equal(url),
        url_length(url),
        hostname_length(url),
        digit_count(url),
        letter_count(url),
        count_special_characters(url),
        number_of_parameters(url),
        number_of_fragments(url),
        is_encoded(url),
        unusual_character_ratio(url),
        suspicious_words(url),
        data.content_length
    ]

@app.post("/predict")
def predict(features: Features):
    try:
        X_input = encode_inputs(features)
        X_scaled = scaler.transform([X_input])
        prob = model.predict_proba(X_scaled)[0][1]  # probability of class 1
        prediction = int(model.predict(X_scaled)[0])
        return {"prediction": prediction, "probability": float(prob)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
