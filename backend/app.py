import os, json
from pathlib import Path
from typing import Optional
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
WEIGHTS = MODEL_DIR / "wildfire_classifier.pth"
META = MODEL_DIR / "model_metadata.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = FastAPI(title="WildfireAI inference API", version="1.0.0")
origins = [x.strip() for x in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET","POST"], allow_headers=["*"])
model = None
metadata = {}

def build_model(architecture: str, num_classes: int = 2):
    if architecture == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, num_classes)
    elif architecture == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
    else:
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, num_classes)
    return m

def load_artifact():
    global model, metadata
    if not WEIGHTS.exists() or not META.exists():
        model, metadata = None, {}
        return
    metadata = json.loads(META.read_text())
    arch = metadata.get("architecture", "efficientnet_b0")
    model = build_model(arch, len(metadata.get("classes", ["fire","no_fire"])))
    state = torch.load(WEIGHTS, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()

load_artifact()
preprocess = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

@app.get("/health")
def health():
    return {"status":"ok", "model_loaded": model is not None, "device":str(DEVICE)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Trained model not found. Run the notebook and place model weights and metadata in backend/models/.")
    if file.content_type not in {"image/jpeg","image/png","image/webp"}:
        raise HTTPException(415, "Only JPG, PNG and WEBP images are accepted.")
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 10 MB.")
    try:
        image = Image.open(__import__("io").BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Invalid image file.")
    x = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    classes = metadata.get("classes", ["fire","no_fire"])
    fire_idx = classes.index("fire") if "fire" in classes else 0
    fire_prob = float(probs[fire_idx])
    threshold = float(metadata.get("decision_threshold", 0.5))
    is_fire = fire_prob >= threshold
    confidence = fire_prob if is_fire else 1.0 - fire_prob
    # A model probability is not a calibrated estimate of real-world danger.
    risk = "High" if is_fire and fire_prob >= 0.85 else ("Moderate" if is_fire else "Not indicated")
    if is_fire:
        assessment = ("The image classifier found visual patterns associated with fire. Treat this as an unverified alert: "
                      "check the location through trusted sources and notify local forest/fire authorities if the concern is credible. "
                      "Do not approach the area.")
    else:
        assessment = ("The model did not classify this image as fire-positive. This does not prove the area is safe; "
                      "smoke may be distant, obscured, outside the frame, or missed by the model. Use official alerts and human review.")
    return {"prediction":"fire" if is_fire else "no_fire", "confidence":confidence,
            "fire_probability":fire_prob, "risk_level":risk, "model_name":metadata.get("model_name", metadata.get("architecture","trained model")),
            "assessment":assessment}
