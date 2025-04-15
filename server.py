# Python program made for the Synoptic Project
# Provides an API access to the model for use with website.
# Created by Jakub Swiniarski
# ID: 22544938

from contextlib import asynccontextmanager
from enum import Enum

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import RobertaTokenizer

from logs import Logger

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 256
API_MODEL = {}
LOG = Logger("Production")


class ModelTypeCheck(str, Enum):
    sentiment = "sentiment"
    emotion = "emotion"

class PredictionRequest(BaseModel):
    text: str
    model_type: ModelTypeCheck


class PredictionResponse(BaseModel):
    status: str
    prediction: str


class HealthResponse(BaseModel):
    status: str
    tokenizer_loaded: bool
    sentiment_model_loaded: bool
    emotion_model_loaded: bool
    device: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    global LOG, API_MODEL, DEVICE
    LOG.success("Running LIFESPAN start up for API")
    LOG.info(f"Using device: {DEVICE}")

    API_MODEL["TOKENIZER"] = None

    API_MODEL["SENTIMENT_MODEL"] = None
    API_MODEL["SENTIMENT_EPOCH"] = 4
    API_MODEL["SENTIMENT_IDS"] = {0: 'negative', 1: 'neutral', 2: 'positive'}

    API_MODEL["EMOTION_MODEL"] = None
    API_MODEL["EMOTION_EPOCH"] = 5
    API_MODEL["EMOTION_IDS"] = {0: 'sarcasm', 1: 'fear', 2: 'love', 3: 'neutral', 4: 'sadness', 5: 'surprise', 6: 'joy',
                                7: 'anger'}

    # LOAD TOKENIZER SO THAT THE MODEL CAN BE FED USER INPUT
    LOG.info("Initialising RoBERTa tokenizer from roberta-base")
    try:
        API_MODEL["TOKENIZER"] = RobertaTokenizer.from_pretrained('roberta-base',
                                                                  truncation=True, do_lower_case=True)
        LOG.success("Tokenizer initialized")

    except Exception as exception:
        LOG.error(f"Failed to initialize tokenizer: {exception}")

    # LOAD SENTIMENT MODEL BASED ON THE API MODEL EPOCH VERSION
    LOG.info(f"Loading sentiment model at {API_MODEL['SENTIMENT_EPOCH']} epochs..")
    try:
        API_MODEL["SENTIMENT_MODEL"] = torch.load(f"models/sentiment_epoch{API_MODEL["SENTIMENT_EPOCH"]}.bin",
                                                  map_location=torch.device(DEVICE),
                                                  weights_only=False)
        API_MODEL["SENTIMENT_MODEL"].to(DEVICE)
        API_MODEL["SENTIMENT_MODEL"].eval()
        LOG.success(f"Sentiment model loaded successfully to {DEVICE}")
    except Exception as exception:
        LOG.error(f"Failed to load sentiment model from storage: {exception}")

    # LOAD EMOTION MODEL BASED ON THE API MODEL EPOCH VERSION
    LOG.info(f"Loading emotion model at {API_MODEL['EMOTION_EPOCH']} epochs..")
    try:
        API_MODEL["EMOTION_MODEL"] = torch.load(f"models/emotion_epoch{API_MODEL["EMOTION_EPOCH"]}.bin",
                                                map_location=torch.device(DEVICE),
                                                weights_only=False)
        API_MODEL["EMOTION_MODEL"].to(DEVICE)
        API_MODEL["EMOTION_MODEL"].eval()
        LOG.success(f"Emotion model loaded successfully to {DEVICE}")
    except Exception as exception:
        LOG.error(f"Failed to load emotion model from storage: {exception}")

    LOG.success("Finished LIFESPAN start up")

    yield

    LOG.success("Shutting down LIFESPAN")
    API_MODEL.clear()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        LOG.info("Cleared models from GPU memory")
    LOG.success("Shutdown finished")


app = FastAPI(title="Synoptic Project - Jakub Swiniarski",
              description="API access for Sentiment / Emotion models",
              version="22544938",
              lifespan=lifespan)


@app.post("/predict",
          response_model=PredictionResponse,
          summary="Predict Sentiment or Emotion",
          description="Analyzes the provided text using the specified model type ('sentiment' or 'emotion') and returns a prediction.")
async def predict(request: PredictionRequest):
    input_text = request.text
    model_type = request.model_type.lower()
    model = None
    label_map = None
    output = None
    LOG.success(f"Predicting for text: '{input_text[:MAX_LEN]}'")

    if model_type == "sentiment":
        model = API_MODEL["SENTIMENT_MODEL"]
        label_map = API_MODEL["SENTIMENT_IDS"]
    elif model_type == "emotion":
        model = API_MODEL["EMOTION_MODEL"]
        label_map = API_MODEL["EMOTION_IDS"]
    LOG.success(f"Using model for the predicting: '{model_type}, using these labels: {label_map}'")

    try:
        inputs = API_MODEL.get("TOKENIZER").encode_plus(
            input_text,
            None,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_token_type_ids=True,
            return_tensors='pt'
        )
        ids = inputs['input_ids'].to(DEVICE, dtype=torch.long)
        mask = inputs['attention_mask'].to(DEVICE, dtype=torch.long)
        token_type_ids = inputs['token_type_ids'].to(DEVICE, dtype=torch.long)

        with torch.no_grad():
            outputs = model(ids, mask, token_type_ids)
            predicted_index = torch.argmax(outputs, dim=1).item()
            output = label_map.get(predicted_index, "UNKNOWN").upper()
            LOG.success(f"Prediction: Index={predicted_index}, Label='{output}'")

    except Exception as e:
        LOG.error(f"Failed during prediction process: {e}")

    return PredictionResponse(
        status="OK" if (API_MODEL.get("TOKENIZER") and
                        (API_MODEL.get("SENTIMENT_MODEL") or API_MODEL.get("EMOTION_MODEL")))
        else "BAD",
        prediction="UNKNOWN" if output is None else output
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="OK" if (API_MODEL.get("TOKENIZER") and
                        (API_MODEL.get("SENTIMENT_MODEL") or API_MODEL.get("EMOTION_MODEL")))
        else "BAD",
        tokenizer_loaded=API_MODEL.get("TOKENIZER") is not None,
        sentiment_model_loaded=API_MODEL.get("SENTIMENT_MODEL") is not None,
        emotion_model_loaded=API_MODEL.get("EMOTION_MODEL") is not None,
        device=DEVICE
    )


if __name__ == "__main__":
    LOG.success("Starting API Server..")
    uvicorn.run("server:app", host="0.0.0.0", port=2254)
