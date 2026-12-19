import os
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from inference import inference_metadata, predict_entities
from schemas import EntityResult, PredictRequest, PredictResponse

app = FastAPI(title="SkillLens API", version="1.0.0")
logger = logging.getLogger(__name__)

origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health", response_model=None)
def health() -> dict | JSONResponse:
    metadata = inference_metadata()
    if metadata["status"] != "ok":
        return JSONResponse(status_code=503, content=metadata)
    return metadata


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse | JSONResponse:
    try:
        entities = predict_entities(request.text)
    except Exception:  # Keep API failures readable without returning tracebacks.
        logger.exception("NER inference failed")
        return JSONResponse(status_code=500, content={"detail": "Model inference failed. Check the backend logs."})
    return PredictResponse(
        entities=[EntityResult(text=e.text, label=e.label, start=e.start, end=e.end) for e in entities]
    )


