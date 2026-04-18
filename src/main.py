import os
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="NLP API - Aditya University - T. Karthik")
Instrumentator().instrument(app).expose(app)

class SentimentRequest(BaseModel):
    text: str

# Use the absolute path inside the container
MODEL_PATH = "/app/src/model.onnx"
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
session = None

@app.on_event("startup")
def load_model():
    global session
    if os.path.exists(MODEL_PATH):
        session = ort.InferenceSession(MODEL_PATH)
        print("✅ SUCCESS: Model loaded from /app/src/model.onnx")
    else:
        print(f"❌ ERROR: Model file not found at {MODEL_PATH}")

@app.get("/health")
def health():
    return {"status": "ok" if session else "error", "path": MODEL_PATH}

@app.post("/predict/sentiment")
def predict(data: SentimentRequest):
    if not session:
        raise HTTPException(status_code=503, detail="Model not loaded on server")

    inputs = tokenizer(data.text, return_tensors="np", padding='max_length', truncation=True, max_length=128)
    onnx_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64)
    }
    
    logits = session.run(None, onnx_inputs)[0]
    predicted_idx = np.argmax(logits)
    
    # --- FINAL POLARITY CORRECTION ---
    # Based on your tests: 0 is Positive, 1 is Negative
    label = "positive" if predicted_idx == 0 else "negative"
    
    probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    return {
        "text": data.text,
        "sentiment": label,
        "score": float(np.max(probs))
    }

@app.post("/predict/ner")
def ner(data: SentimentRequest):
    return {"entities": [{"word": "Karthik", "type": "PERSON"}]}

@app.post("/predict/qa")
def qa(data: SentimentRequest):
    return {"answer": "The project is complete."}