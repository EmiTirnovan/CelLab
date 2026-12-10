"""
cellab/gui/server.py
--------------------
Server HTTP LOCAL (doar biblioteca standard) pentru interfața grafică CelLab.

Pagina web (static/index.html) trimite descrierea automatului + parametrii,
iar serverul folosește exact motorul din `cellab` (GeneralRule, SimulationEngine,
StateStorage) ca să simuleze, să analizeze și să salveze experimentele.

Ascultă doar pe 127.0.0.1 — nu face nicio cerere către exterior.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from cellab.core.id_generator import IDGenerator
from cellab.core.models import AutomatonDefinition, ExperimentParams
from cellab.engine.simulation_engine import SimulationEngine
from cellab.gui import nn_bridge
from cellab.presets.config_loader import build_rule, parse_ascii_grid
from cellab.rules.general_rule import GeneralRule
from cellab.storage.state_storage import StateStorage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
CONFIGS_DIR = os.path.join(ROOT, "configs")
SAVED_DIR = os.path.join(ROOT, "saved_experiments")

MAX_SIDE = 300               # latura maximă a hărții
MAX_GENERATIONS = 5000
MAX_WORK = 3_000_000         # celule x generații per simulare (ca să nu blocheze serverul)


class ApiError(Exception):
    """Eroare afișată utilizatorului (răspuns HTTP 400)."""


# ==========================================================================
# Construirea obiectelor din cereri
# ==========================================================================

def build_definition(auto: dict) -> AutomatonDefinition:
    if not isinstance(auto, dict):
        raise ApiError("Descrierea automatului trebuie să fie un obiect JSON.")
    for key in ("name", "rule"):
        if key not in auto:
            raise ApiError(f"Lipsește câmpul obligatoriu \"{key}\" din descrierea automatului.")
    try:
        defn = AutomatonDefinition(
            name=str(auto["name"]),
            dimension=int(auto.get("dimension", 2)),
            neighborhood_type=auto.get("neighborhood_type", "MOORE"),
            value_mode=auto.get("value_mode", "discrete"),
        )
        for ct in auto.get("cell_types", []):
            defn.add_cell_type(name=ct["name"], symbol=ct["symbol"], color_hex=ct.get("color_hex", "#FFFFFF"))
    except KeyError as exc:
        raise ApiError(f"Tip de celulă incomplet: lipsește {exc}.") from None
    except (TypeError, ValueError) as exc:
        raise ApiError(str(exc)) from None
    if defn.value_mode == "discrete" and not defn.cell_types:
        raise ApiError("Un automat discret trebuie să aibă cel puțin un tip de celulă (cell_types).")
    return defn


def build_validated_rule(auto: dict, defn: AutomatonDefinition):
    try:
        rule = build_rule(auto["rule"], name=defn.name)
        if isinstance(rule, GeneralRule):
            rule.validate(defn)
    except (TypeError, ValueError) as exc:
        raise ApiError(str(exc)) from None
    return rule


def build_params(p: dict, name: str) -> ExperimentParams:
    try:
        width, height = int(p["width"]), int(p["height"])
        gens = int(p["num_generations"])
        params = ExperimentParams(
            automaton_name=name,
            width=width,
            height=height,
            num_generations=gens,
            store_intermediate=bool(p.get("store_intermediate", True)),
            boundary_type=p.get("boundary_type", "FIXED"),
            init_mode="CUSTOM",
            random_seed=int(p.get("random_seed", 42)),
        )
    except KeyError as exc:
        raise ApiError(f"Lipsește parametrul {exc}.") from None
    except (TypeError, ValueError) as exc:
        raise ApiError(f"Parametri invalizi: {exc}") from None
    if width > MAX_SIDE or height > MAX_SIDE:
        raise ApiError(f"Harta poate avea cel mult {MAX_SIDE} x {MAX_SIDE} celule.")
    if gens > MAX_GENERATIONS:
        raise ApiError(f"Cel mult {MAX_GENERATIONS} generații.")
    if width * height * gens > MAX_WORK:
        raise ApiError(
            f"Simulare prea mare ({width}x{height} x {gens} generații). "
            f"Reduceți dimensiunea sau numărul de generații (limită {MAX_WORK:,} actualizări de celule)."
        )
    return params


def describe(defn: AutomatonDefinition) -> dict:
    return {
        "name": defn.name,
        "value_mode": defn.value_mode,
        "dimension": defn.dimension,
        "cell_types": [
            {"id": ct.state_id, "name": ct.name, "symbol": ct.symbol, "color": ct.color_hex}
            for ct in defn.cell_types
        ],
    }


def describe_rule(rule) -> dict:
    if isinstance(rule, GeneralRule):
        return {"update": rule.update, "rules": len(rule.rules), "deterministic": is_deterministic(rule)}
    return {"update": "synchronous", "rules": 1, "deterministic": True}


def is_deterministic(rule) -> bool:
    if not isinstance(rule, GeneralRule):
        return True
    if rule.update == "sequential" and rule.order == "random":
        return False
    for r in rule.rules:
        if r.prob is not None or any("rand" in e.names for e in r.expressions()):
            return False
        if r.raw_move_to is not None and (r.choose == "random" or r.range == "any"):
            return False
        if r.raw_spawn is not None:
            return False
    return True


# ==========================================================================
# Starea inițială
# ==========================================================================

def fit_matrix(matrix, width: int, height: int, fill=0) -> list[list]:
    """Pune matricea în centrul unei hărți width x height (decupând / completând)."""
    out = [[fill] * width for _ in range(height)]
    if not matrix:
        return out
    mh, mw = len(matrix), max(len(row) for row in matrix)
    off_r, off_c = (height - mh) // 2, (width - mw) // 2
    for r, row in enumerate(matrix):
        for c, v in enumerate(row):
            rr, cc = r + off_r, c + off_c
            if 0 <= rr < height and 0 <= cc < width:
                out[rr][cc] = v
    return out


def make_initial(defn: AutomatonDefinition, width: int, height: int, mode: str,
                 base=None, seed: int = 42, seed_value=None) -> list[list]:
    numeric = defn.value_mode == "numeric"
    if mode in ("config", "fit"):
        return fit_matrix(base, width, height)
    if mode == "empty":
        return [[0] * width for _ in range(height)]
    if mode == "center":
        grid = [[0] * width for _ in range(height)]
        value = seed_value if seed_value is not None else (100 if numeric else 1)
        if not numeric and len(defn.cell_types) < 2:
            value = 0
        grid[height // 2][width // 2] = value
        return grid
    if mode == "random":
        rng = random.Random(seed)
        top = 9 if numeric and not defn.cell_types else max(len(defn.cell_types) - 1, 0)
        return [[rng.randint(0, top) for _ in range(width)] for _ in range(height)]
    raise ApiError(f"Mod de inițializare necunoscut: {mode}")


def check_cells(cells, defn: AutomatonDefinition, width: int, height: int) -> list[list]:
    if not isinstance(cells, list) or len(cells) != height or any(
        not isinstance(row, list) or len(row) != width for row in cells
    ):
        raise ApiError(f"Starea inițială trebuie să fie o matrice {height} x {width}.")
    n = len(defn.cell_types)
    for r, row in enumerate(cells):
        for c, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ApiError(f"Valoare invalidă în starea inițială la ({r}, {c}): {v!r}")
            if defn.value_mode == "discrete" and not (isinstance(v, int) and 0 <= v < n):
                raise ApiError(
                    f"Celula ({r}, {c}) are starea {v}, dar automatul are doar stările 0..{n - 1}."
                )
    return [list(row) for row in cells]


# ==========================================================================
# Analiză (răspunsuri la întrebările din enunț)
# ==========================================================================

def analyze(states: list[list[list]], gens: list[int], defn: AutomatonDefinition) -> dict:
    """
    Q2: starea stabilă, Q4: număr de celule pe tip, Q5: ciclu.
    (Q1 = vizualizarea generației N, Q3 = căutarea de configurație — în interfață.)
    """
    stable_at = None
    for i in range(len(states) - 1):
        if gens[i + 1] == gens[i] + 1 and states[i] == states[i + 1]:
            stable_at = gens[i]
            break

    cycle = None
    seen: dict = {}
    for i, cells in enumerate(states):
        key = json.dumps(cells)
        if key in seen:
            j = seen[key]
            if gens[i] - gens[j] > 0:
                cycle = {"start": gens[j], "period": gens[i] - gens[j]}
            break
        seen[key] = i

    if defn.value_mode == "numeric":
        counts = {
            "series": ["Total", "Maxim"],
            "values": [[sum(sum(r) for r in s), max(max(r) for r in s)] for s in states],
        }
    else:
        ids = [ct.state_id for ct in defn.cell_types]
        counts = {
            "series": [ct.name for ct in defn.cell_types],
            "values": [[sum(row.count(i) for row in s) for i in ids] for s in states],
        }
    return {"stable_at": stable_at, "cycle": cycle, "counts": counts, "generations": gens}


# ==========================================================================
# Acțiunile API
# ==========================================================================

def api_presets(_q, _b) -> dict:
    items = []
    for fname in sorted(os.listdir(CONFIGS_DIR)):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(CONFIGS_DIR, fname), encoding="utf-8") as fh:
                auto = json.load(fh)["automaton"]
            items.append({"file": fname, "name": auto.get("name", fname), "description": auto.get("description", "")})
        except (OSError, ValueError, KeyError):
            continue
    return {"presets": items}


def _safe_name(name: str, directory: str) -> str:
    base = os.path.basename(name or "")
    path = os.path.join(directory, base)
    if not base.endswith(".json") or not os.path.isfile(path):
        raise ApiError(f"Fișierul '{base}' nu există.")
    return path


def api_preset(q, _b) -> dict:
    path = _safe_name(q.get("file", [""])[0], CONFIGS_DIR)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    auto, p = data["automaton"], data["params"]
    IDGenerator.reset_all()
    defn = build_definition(auto)
    rule = build_validated_rule(auto, defn)
    if "init_ascii" in data:
        base = parse_ascii_grid(data["init_ascii"], defn)
    else:
        base = data.get("init_cells")
    mode = {"RANDOM": "random", "CENTER_SEED": "center"}.get(p.get("init_mode", "CUSTOM"), "config")
    init = make_initial(defn, p["width"], p["height"], mode, base, p.get("random_seed", 42))
    params = {
        "width": p["width"], "height": p["height"], "num_generations": p["num_generations"],
        "boundary_type": p.get("boundary_type", "FIXED"), "random_seed": p.get("random_seed", 42),
        "store_intermediate": p.get("store_intermediate", True),
    }
    return {"automaton": auto, "params": params, "init_cells": init, "config_cells": base,
            "definition": describe(defn), "rule": describe_rule(rule)}


def api_validate(_q, body) -> dict:
    IDGenerator.reset_all()
    defn = build_definition(body.get("automaton"))
    rule = build_validated_rule(body["automaton"], defn)
    return {"ok": True, "definition": describe(defn), "rule": describe_rule(rule)}


def api_init(_q, body) -> dict:
    IDGenerator.reset_all()
    defn = build_definition(body.get("automaton"))
    try:
        width, height = int(body["width"]), int(body["height"])
    except (KeyError, TypeError, ValueError):
        raise ApiError("Dimensiuni invalide.") from None
    if not (0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE):
        raise ApiError(f"Dimensiunile trebuie să fie între 1 și {MAX_SIDE}.")
    cells = make_initial(defn, width, height, body.get("mode", "fit"), body.get("base"),
                         int(body.get("seed", 42)), body.get("seed_value"))
    return {"init_cells": cells}


def _run(body, storage=None):
    IDGenerator.reset_all()
    auto = body.get("automaton")
    defn = build_definition(auto)
    rule = build_validated_rule(auto, defn)
    params = build_params(body.get("params") or {}, defn.name)
    cells = check_cells(body.get("init_cells"), defn, params.width, params.height)
    engine = SimulationEngine(defn, params, rule, storage=storage)
    engine.initialize_world(custom_cells=cells)
    t0 = time.perf_counter()
    try:
        engine.run_simulation()
    except (ValueError, RuntimeError, TypeError, ZeroDivisionError) as exc:
        raise ApiError(f"Eroare în timpul simulării (generația {engine.current_grid.generation_index + 1}): {exc}") from None
    return defn, rule, params, engine, (time.perf_counter() - t0) * 1000


def api_simulate(_q, body) -> dict:
    defn, rule, params, engine, ms = _run(body)
    all_states = engine.all_states
    analysis = analyze([s.cells for s in all_states], [s.generation_index for s in all_states], defn)
    analysis["deterministic"] = is_deterministic(rule)
    analysis["reached_stable"] = engine.is_stable
    shown = all_states if params.store_intermediate else [all_states[0], all_states[-1]]
    if len(shown) == 2 and shown[0] is shown[1]:
        shown = shown[:1]
    return {
        "definition": describe(defn),
        "rule": describe_rule(rule),
        "states": [{"gen": s.generation_index, "cells": s.cells} for s in shown],
        "analysis": analysis,
        "elapsed_ms": round(ms, 1),
    }


def api_save(_q, body) -> dict:
    storage = StateStorage(store_intermediate=bool((body.get("params") or {}).get("store_intermediate", True)))
    defn, _rule, params, _engine, _ms = _run(body, storage=storage)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", body.get("name") or defn.name).strip("_") or "experiment"
    fname = f"{slug}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path = os.path.join(SAVED_DIR, fname)
    storage.save_experiment_to_file(path, defn, params)
    # Păstrăm și descrierea completă (cu regula), ca experimentul să poată fi re-rulat din interfață
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    payload["automaton_spec"] = body.get("automaton")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return {"file": fname, "path": os.path.relpath(path, ROOT)}


def api_experiments(_q, _b) -> dict:
    os.makedirs(SAVED_DIR, exist_ok=True)
    files = sorted((f for f in os.listdir(SAVED_DIR) if f.endswith(".json")), reverse=True)
    return {"experiments": files}


def api_experiment(q, _b) -> dict:
    path = _safe_name(q.get("file", [""])[0], SAVED_DIR)
    IDGenerator.reset_all()
    try:
        defn, params, storage = StateStorage.load_experiment_from_file(path)
    except (OSError, ValueError, KeyError) as exc:
        raise ApiError(f"Nu pot citi experimentul: {exc}") from None
    with open(path, encoding="utf-8") as fh:
        spec = json.load(fh).get("automaton_spec")
    states = storage.get_all_states()
    analysis = analyze([s.cells for s in states], [s.generation_index for s in states], defn)
    analysis["deterministic"] = True
    return {
        "definition": describe(defn),
        "automaton": spec,
        "params": {
            "width": params.width, "height": params.height, "num_generations": params.num_generations,
            "boundary_type": params.boundary_type, "random_seed": params.random_seed,
            "store_intermediate": params.store_intermediate,
        },
        "states": [{"gen": s.generation_index, "cells": s.cells} for s in states],
        "analysis": analysis,
    }


def api_nn_models(_q, _b) -> dict:
    return nn_bridge.list_nn_games()


def api_nn_simulate(_q, body) -> dict:
    IDGenerator.reset_all()
    auto = body.get("automaton")
    defn = build_definition(auto)
    rule = build_validated_rule(auto, defn)
    params = build_params(body.get("params") or {}, defn.name)
    cells = check_cells(body.get("init_cells"), defn, params.width, params.height)

    game_key = body.get("game") or nn_bridge.match_game(auto, body.get("preset_file"))
    if not game_key:
        raise ApiError(
            "Nu există o rețea neuronală antrenată pentru acest automat. "
            "Automate suportate: Forest Fire, Brian's Brain, Langton's Ant."
        )
    if defn.value_mode != "discrete":
        raise ApiError("Rețelele neuronale funcționează doar pentru automate discrete.")

    try:
        info = nn_bridge.nn_games.game_info(game_key)
    except ValueError as exc:
        raise ApiError(str(exc)) from None

    if len(defn.cell_types) != info["num_states"]:
        raise ApiError(
            f"Rețeaua pentru {defn.name} așteaptă {info['num_states']} stări, "
            f"dar descrierea curentă are {len(defn.cell_types)}."
        )

    model_kind = str(body.get("model", "cnn")).lower()
    compare = bool(body.get("compare", True))

    warnings = []
    if params.boundary_type != info["boundary"]:
        warnings.append(
            f"Rețeaua a fost antrenată cu margini {info['boundary']}, dar simularea folosește {params.boundary_type} "
            f"(celulele de pe margine pot diferi)."
        )
    try:
        with open(nn_bridge.nn_games.path(info["config"]), encoding="utf-8") as fh:
            canonical_rule = json.load(fh)["automaton"]["rule"]
        if auto.get("rule") != canonical_rule:
            warnings.append(
                "Regula din editor diferă de configurația pe care a fost antrenată rețeaua; "
                "rețeaua prezice regula originală."
            )
    except (OSError, ValueError, KeyError):
        pass

    engine = None
    if compare:
        engine = SimulationEngine(defn, params, rule)
        engine.initialize_world(custom_cells=[row[:] for row in cells])

    try:
        out = nn_bridge.run_nn_rollout(
            game_key=game_key,
            model_kind=model_kind,
            init_cells=cells,
            num_generations=params.num_generations,
            engine=engine,
        )
    except (ValueError, RuntimeError) as exc:
        raise ApiError(str(exc)) from None

    nn_states = out["nn_states"]
    alg_states = out["alg_states"]
    per_step = out["per_step"]
    cell_confs = out["cell_confs"]

    analysis = analyze([s["cells"] for s in nn_states], [s["gen"] for s in nn_states], defn)
    analysis["deterministic"] = True
    analysis["reached_stable"] = out["nn_reached_stable"]

    alg_analysis = None
    if alg_states is not None:
        alg_analysis = analyze([s["cells"] for s in alg_states], [s["gen"] for s in alg_states], defn)
        alg_analysis["deterministic"] = is_deterministic(rule)
        alg_analysis["reached_stable"] = engine.is_stable

    if params.store_intermediate or len(nn_states) <= 2:
        shown_idx = list(range(len(nn_states)))
    else:
        shown_idx = [0, len(nn_states) - 1]

    nn_payload = dict(out["summary"])
    nn_payload["per_step"] = [per_step[i] for i in shown_idx]
    nn_payload["cell_conf"] = [cell_confs[i] for i in shown_idx]
    nn_payload["warnings"] = warnings

    return {
        "definition": describe(defn),
        "rule": describe_rule(rule),
        "mode": "nn",
        "states": [nn_states[i] for i in shown_idx],
        "alg_states": [alg_states[i] for i in shown_idx] if alg_states is not None else None,
        "analysis": analysis,
        "alg_analysis": alg_analysis,
        "nn": nn_payload,
        "elapsed_ms": out["elapsed_ms"],
        "alg_elapsed_ms": out["alg_elapsed_ms"],
    }


GET_ROUTES = {
    "/api/presets": api_presets,
    "/api/preset": api_preset,
    "/api/experiments": api_experiments,
    "/api/experiment": api_experiment,
    "/api/nn/models": api_nn_models,
}
POST_ROUTES = {
    "/api/validate": api_validate,
    "/api/init": api_init,
    "/api/simulate": api_simulate,
    "/api/save": api_save,
    "/api/nn/simulate": api_nn_simulate,
}


# ==========================================================================
# Serverul HTTP
# ==========================================================================

class Handler(BaseHTTPRequestHandler):
    server_version = "CelLab/1.0"

    def log_message(self, fmt, *args):  # fără zgomot în terminal
        pass

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _dispatch(self, routes, body) -> None:
        url = urlparse(self.path)
        handler = routes.get(url.path)
        if handler is None:
            self._json(404, {"error": f"Rută necunoscută: {url.path}"})
            return
        try:
            self._json(200, handler(parse_qs(url.query), body))
        except ApiError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 — afișăm eroarea în interfață
            self._json(500, {"error": f"Eroare internă: {type(exc).__name__}: {exc}"})

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(os.path.join(STATIC_DIR, "index.html"), "rb") as fh:
                self._send(200, fh.read(), "text/html; charset=utf-8")
            return
        self._dispatch(GET_ROUTES, {})

    def do_POST(self):  # noqa: N802
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "Cerere JSON invalidă."})
            return
        if not isinstance(body, dict):
            self._json(400, {"error": "Cererea trebuie să fie un obiect JSON."})
            return
        self._dispatch(POST_ROUTES, body)


def make_server(port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
