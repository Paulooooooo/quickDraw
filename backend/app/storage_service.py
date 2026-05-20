import json
from pathlib import Path
from typing import Any, Dict, List


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DRAWINGS_DIR = BASE_DIR / "drawings"
GAMES_FILE = DATA_DIR / "games.json"


def init_storage() -> None:
    """
    Crée les dossiers et fichiers nécessaires si absents.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DRAWINGS_DIR.mkdir(parents=True, exist_ok=True)

    if not GAMES_FILE.exists():
        GAMES_FILE.write_text("[]", encoding="utf-8")


def save_drawing(game_id: str, image_bytes: bytes) -> str:
    """
    Sauvegarde le dessin utilisateur en local au format PNG.
    Retourne le chemin du fichier sauvegardé.
    """
    init_storage()

    drawing_path = DRAWINGS_DIR / f"{game_id}.png"
    drawing_path.write_bytes(image_bytes)

    return str(drawing_path)


def read_games() -> List[Dict[str, Any]]:
    """
    Lit l'historique des parties depuis le fichier JSON.
    """
    init_storage()

    try:
        return json.loads(GAMES_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_game(game: Dict[str, Any]) -> None:
    """
    Ajoute une partie dans l'historique local.
    """
    init_storage()

    games = read_games()
    games.append(game)

    GAMES_FILE.write_text(
        json.dumps(games, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def clear_games() -> None:
    """
    Vide l'historique des parties.
    Utile pendant les tests.
    """
    init_storage()
    GAMES_FILE.write_text("[]", encoding="utf-8")