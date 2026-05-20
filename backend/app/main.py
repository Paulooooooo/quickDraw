import base64
import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.model_service import predict_image
from app.storage_service import (
    init_storage,
    save_drawing,
    save_game,
    read_games,
    clear_games,
)


app = FastAPI(
    title="Pictionary ML API",
    description="API locale pour une application Pictionary avec reconnaissance de dessins.",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    image: str
    target_word: Optional[str] = None
    duration_ms: Optional[int] = 0


class PredictResponse(BaseModel):
    game_id: str
    target_word: Optional[str]
    predicted_word: str
    success: bool
    duration_ms: int
    score: int
    drawing_path: str
    top_5: list


@app.on_event("startup")
def startup_event():
    init_storage()


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "QuickDraw ML API is running"
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Reçoit une image base64 depuis le canvas,
    lance la prédiction ML,
    sauvegarde le dessin,
    sauvegarde le résultat de la partie,
    puis retourne la prédiction au front.
    """

    if not request.image:
        raise HTTPException(status_code=400, detail="Image manquante")

    try:
        image_base64 = request.image

        # Cas courant : data:image/png;base64,AAAA...
        if "," in image_base64:
            image_base64 = image_base64.split(",", 1)[1]

        image_bytes = base64.b64decode(image_base64)

    except Exception:
        raise HTTPException(status_code=400, detail="Image base64 invalide")

    game_id = str(uuid.uuid4())

    drawing_path = save_drawing(game_id, image_bytes)

    predicted_word, top_5 = predict_image(image_bytes)

    target_word = request.target_word
    duration_ms = request.duration_ms or 0

    success = False
    if target_word:
        success = predicted_word.lower() == target_word.lower()

    score = calculate_score(success=success, duration_ms=duration_ms)

    game = {
        "game_id": game_id,
        "target_word": target_word,
        "predicted_word": predicted_word,
        "success": success,
        "duration_ms": duration_ms,
        "score": score,
        "drawing_path": drawing_path,
        "top_5": top_5,
        "created_at": datetime.utcnow().isoformat()
    }

    save_game(game)

    return {
        "game_id": game_id,
        "target_word": target_word,
        "predicted_word": predicted_word,
        "success": success,
        "duration_ms": duration_ms,
        "score": score,
        "drawing_path": drawing_path,
        "top_5": top_5
    }


@app.get("/games")
def get_games():
    """
    Retourne l'historique local des parties.
    """
    return read_games()


@app.delete("/games")
def delete_games():
    """
    Vide l'historique local.
    Utile pendant le développement.
    """
    clear_games()
    return {
        "status": "ok",
        "message": "Historique supprimé"
    }


def calculate_score(success: bool, duration_ms: int) -> int:
    """
    Calcule un score simple.

    Si le modèle trouve le bon mot :
    - score maximum : 1000
    - plus le temps est long, plus le score diminue

    Si le modèle ne trouve pas :
    - score = 0
    """
    if not success:
        return 0

    score = 1000 - int(duration_ms / 10)

    return max(score, 100)