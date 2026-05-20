import io
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "model.onnx"
LABELS_PATH = BASE_DIR / "models" / "labels.json"


DEFAULT_LABELS = [
    "cat",
    "dog",
    "house",
    "tree",
    "car",
    "bicycle",
    "airplane",
    "fish",
    "flower",
    "sun"
]


_session = None
_labels = None


def load_labels() -> List[str]:
    """
    Charge les labels depuis models/labels.json.
    Si le fichier n'existe pas, retourne des labels par défaut.
    """
    if LABELS_PATH.exists():
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    return DEFAULT_LABELS


def load_model():
    """
    Charge le modèle ONNX une seule fois.
    Si le modèle n'existe pas encore, retourne None.
    """
    global _session, _labels

    if _labels is None:
        _labels = load_labels()

    if _session is not None:
        return _session

    if not MODEL_PATH.exists():
        return None

    try:
        import onnxruntime as ort
        _session = ort.InferenceSession(str(MODEL_PATH))
        return _session
    except Exception as e:
        print(f"Erreur lors du chargement du modèle ONNX : {e}")
        return None


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Convertit le dessin en image 28x28 grayscale normalisée.

    Format de sortie :
    - NCHW : (1, 1, 28, 28)

    Ce format convient souvent aux modèles PyTorch exportés en ONNX.
    Si ton modèle attend NHWC, il faudra utiliser : (1, 28, 28, 1).
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("L")

    # Fond blanc + traits noirs : selon ton dataset, tu peux inverser ensuite.
    image = image.resize((28, 28))

    arr = np.array(image).astype(np.float32) / 255.0

    # Si ton modèle a été entraîné avec fond noir et traits blancs,
    # décommente cette ligne :
    # arr = 1.0 - arr

    arr = arr.reshape(1, 1, 28, 28)

    return arr


def softmax(x: np.ndarray) -> np.ndarray:
    """
    Applique softmax si la sortie du modèle n'est pas déjà une probabilité.
    """
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / exp_x.sum()


def fake_prediction() -> Tuple[str, List[Dict[str, float]]]:
    """
    Prédiction temporaire pour développer sans modèle ML.
    """
    labels = load_labels()

    top_5 = [
        {"label": labels[0], "confidence": 0.82},
        {"label": labels[1], "confidence": 0.10},
        {"label": labels[2], "confidence": 0.04},
        {"label": labels[3], "confidence": 0.03},
        {"label": labels[4], "confidence": 0.01},
    ]

    return top_5[0]["label"], top_5


def predict_image(image_bytes: bytes) -> Tuple[str, List[Dict[str, float]]]:
    """
    Lance la prédiction sur une image.
    Retourne :
    - le label prédit
    - le top 5 des prédictions
    """
    global _labels

    session = load_model()

    if _labels is None:
        _labels = load_labels()

    # Si le modèle n'est pas encore disponible, on retourne une prédiction simulée.
    if session is None:
        return fake_prediction()

    input_tensor = preprocess_image(image_bytes)

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})

    raw_output = outputs[0][0]

    # Si le modèle retourne déjà des probabilités, softmax n'est pas obligatoire.
    probabilities = softmax(raw_output)

    top_indices = probabilities.argsort()[-5:][::-1]

    top_5 = []

    for index in top_indices:
        label = _labels[index] if index < len(_labels) else f"class_{index}"
        confidence = float(probabilities[index])

        top_5.append({
            "label": label,
            "confidence": confidence
        })

    predicted_word = top_5[0]["label"]

    return predicted_word, top_5