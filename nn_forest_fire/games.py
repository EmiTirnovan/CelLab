"""
Jocurile pentru care avem rețele. Un singur loc din care train.py, verify.py și
predict_one.py află, pentru fiecare joc:
  * config   - fișierul din configs/ (regula reală, simbolurile, marginile FIXED/WRAP)
  * npz      - setul de date
  * loader   - modulul care încarcă și împarte datele (load_and_prepare_data)
  * mlp/cnn  - fișierele în care se salvează rețelele

Ca să adaugi un joc nou: generează datele, adaugă o intrare aici, apoi
    python nn_forest_fire/train.py --game <joc>
    python nn_forest_fire/train.py --game <joc> --model cnn
(căile sunt relative la rădăcina proiectului)
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

GAMES = {
    "forest_fire": {
        "config": "configs/forest_fire.json",
        "npz": "dataset/forest_fire_dataset.npz",
        "loader": "train_forest_fire_nn",
        "mlp": "nn_forest_fire/NN_forest_fire_save.pt",
        "cnn": "nn_forest_fire/CNN_NN_forest_fire_save.pt",
    },
    "brians_brain": {
        "config": "configs/brians_brain.json",
        "npz": "dataset/brians_brain_dataset.npz",
        "loader": "train_brians_brain_nn",
        "mlp": "nn_forest_fire/NN_brians_brain_save.pt",
        "cnn": "nn_forest_fire/CNN_NN_brians_brain_save.pt",
    },
    "langtons_ant": {
        "config": "configs/langtons_ant.json",
        "npz": "dataset/langtons_ant_8x8_dataset.npz",
        "loader": "train_langtons_ant_nn",
        "mlp": "nn_forest_fire/NN_langtons_ant_save.pt",
        "cnn": "nn_forest_fire/CNN_NN_langtons_ant_save.pt",
    },
}


def path(rel: str) -> str:
    return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)


def game_info(game: str) -> dict:
    """Intrarea din GAMES + numărul de stări, simbolurile și marginile, citite din config."""
    if game not in GAMES:
        raise ValueError(f"Joc necunoscut '{game}'. Jocuri cu rețele: {', '.join(GAMES)}")
    info = dict(GAMES[game])
    with open(path(info["config"]), encoding="utf-8") as f:
        data = json.load(f)
    cell_types = data["automaton"]["cell_types"]
    info["num_states"] = len(cell_types)
    info["symbols"] = {i: ct["symbol"] for i, ct in enumerate(cell_types)}
    info["boundary"] = data["params"].get("boundary_type", "FIXED")
    return info
