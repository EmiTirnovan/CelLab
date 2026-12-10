"""
cellab/gui/nn_bridge.py
-----------------------
Punte între interfața grafică CelLab și rețelele neuronale PyTorch din `nn_forest_fire/`.

Caracteristici:
  * Importă PyTorch și modelele la cerere (lazy), astfel încât GUI-ul clasic și testele
    unitare fără PyTorch funcționează neschimbat.
  * Păstrează modelele încărcate într-un cache thread-safe pentru inferență instantanee.
  * Suportă ambele arhitecturi:
      - MLP (`ForestFireMLP`): necesită exact dimensiunea pe care a fost antrenat (8x8).
      - CNN (`ForestFireCNN`): complet convoluțional — funcționează pe orice dimensiune HxW.
  * Suportă rulare autoregresivă multi-pas (rețeaua primește doar propriile predicții),
    cu metrici de încredere softmax per celulă/generație și comparație opțională pas cu pas
    cu algoritmul real (`SimulationEngine`).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

from nn_forest_fire import games as nn_games

ROOT = nn_games.ROOT
_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], tuple[Any, dict, dict]] = {}
_META_CACHE: dict[tuple[str, str], dict] = {}
_TORCH_STATE: dict[str, Any] = {"checked": False, "available": False, "version": None, "error": None}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower().replace("'", "")).strip("_")


def torch_status() -> dict[str, Any]:
    """Verifică o singură dată dacă PyTorch este disponibil în mediul Python curent."""
    if not _TORCH_STATE["checked"]:
        try:
            import torch  # noqa: PLC0415

            _TORCH_STATE["available"] = True
            _TORCH_STATE["version"] = torch.__version__
            _TORCH_STATE["error"] = None
        except ImportError as exc:
            _TORCH_STATE["available"] = False
            _TORCH_STATE["version"] = None
            _TORCH_STATE["error"] = str(exc)
        _TORCH_STATE["checked"] = True
    return {
        "available": _TORCH_STATE["available"],
        "version": _TORCH_STATE["version"],
        "error": _TORCH_STATE["error"],
    }


def _game_name_map() -> dict[str, str]:
    """Mapează atât cheile (forest_fire), cât și numele normalizate din configs/ -> cheia jocului."""
    mapping: dict[str, str] = {}
    for key, entry in nn_games.GAMES.items():
        mapping[_norm(key)] = key
        cfg_path = nn_games.path(entry["config"])
        stem = os.path.splitext(os.path.basename(cfg_path))[0]
        mapping[_norm(stem)] = key
        try:
            with open(cfg_path, encoding="utf-8") as fh:
                auto_name = json.load(fh)["automaton"]["name"]
            mapping[_norm(auto_name)] = key
        except (OSError, ValueError, KeyError):
            pass
    return mapping


def match_game(automaton: dict | None = None, preset_file: str | None = None) -> str | None:
    """Identifică jocul NN corespunzător automatului curent, sau None dacă nu există rețea."""
    mapping = _game_name_map()
    if preset_file:
        stem = os.path.splitext(os.path.basename(preset_file))[0]
        if _norm(stem) in mapping:
            return mapping[_norm(stem)]
    if isinstance(automaton, dict) and automaton.get("name"):
        norm_name = _norm(str(automaton["name"]))
        if norm_name in mapping:
            return mapping[norm_name]
    return None


def _extract_meta(ckpt: dict, model_kind: str, rel_file: str, model_obj=None) -> dict:
    cfg = ckpt.get("config", {})
    metrics = ckpt.get("metrics", {}) or {}
    test = metrics.get("test", {}) if isinstance(metrics, dict) else {}
    val = metrics.get("val", {}) if isinstance(metrics, dict) else {}
    chosen = test if test else val
    params_count = None
    if model_obj is not None:
        params_count = sum(p.numel() for p in model_obj.parameters())
    return {
        "available": True,
        "file": rel_file,
        "model": model_kind,
        "height": int(cfg.get("height", 8)),
        "width": int(cfg.get("width", 8)),
        "flexible_size": model_kind == "cnn",
        "num_states": int(cfg.get("num_states", 3)),
        "boundary": cfg.get("boundary", "FIXED"),
        "epoch": ckpt.get("epoch"),
        "test_grid_acc": round(float(chosen["grid_acc"]) * 100.0, 2) if "grid_acc" in chosen else None,
        "test_cell_acc": round(float(chosen["cell_acc"]) * 100.0, 2) if "cell_acc" in chosen else None,
        "params_count": params_count,
    }


def load_nn_model(game_key: str, model_kind: str):
    """Încarcă (sau returnează din cache) (model, cfg, meta) pentru un joc și tip de rețea."""
    model_kind = (model_kind or "").lower()
    if model_kind not in ("mlp", "cnn"):
        raise ValueError(f"Tip de rețea necunoscut: '{model_kind}'. Folosește 'mlp' sau 'cnn'.")
    if game_key not in nn_games.GAMES:
        raise ValueError(
            f"Nu există rețea neuronală antrenată pentru '{game_key}'. "
            f"Jocuri disponibile: {', '.join(nn_games.GAMES)}."
        )

    st = torch_status()
    if not st["available"]:
        raise RuntimeError(
            "PyTorch nu este instalat în mediul Python curent. "
            "Rulează aplicația cu `.venv\\Scripts\\python.exe gui_app.py` "
            "sau instalează `pip install -r nn_forest_fire/requirements.txt`."
        )

    rel_file = nn_games.GAMES[game_key].get(model_kind)
    full_path = nn_games.path(rel_file) if rel_file else ""
    if not rel_file or not os.path.isfile(full_path):
        raise ValueError(f"Fișierul de greutăți '{rel_file}' pentru {game_key} ({model_kind.upper()}) nu există.")

    cache_key = (game_key, model_kind)
    with _CACHE_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        import torch  # noqa: PLC0415
        from nn_forest_fire.model import build_model  # noqa: PLC0415

        ckpt = torch.load(full_path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"])
        model = build_model(cfg).to("cpu")
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        meta = _extract_meta(ckpt, model_kind, rel_file, model_obj=model)
        _MODEL_CACHE[cache_key] = (model, cfg, meta)
        _META_CACHE[cache_key] = meta
        return _MODEL_CACHE[cache_key]


def list_nn_games() -> dict[str, Any]:
    """Returnează catalogul tuturor jocurilor cu rețele neuronale și starea lor."""
    st = torch_status()
    games_out: dict[str, Any] = {}

    for key, entry in nn_games.GAMES.items():
        info = nn_games.game_info(key)
        cfg_file = os.path.basename(entry["config"])
        try:
            with open(nn_games.path(entry["config"]), encoding="utf-8") as fh:
                display_name = json.load(fh)["automaton"]["name"]
        except (OSError, ValueError, KeyError):
            display_name = key

        models_info: dict[str, Any] = {}
        for kind in ("cnn", "mlp"):
            rel = entry.get(kind)
            exists = bool(rel and os.path.isfile(nn_games.path(rel)))
            if not exists:
                models_info[kind] = {"available": False, "file": rel}
                continue
            if st["available"]:
                try:
                    _model, _cfg, meta = load_nn_model(key, kind)
                    models_info[kind] = dict(meta)
                except Exception as exc:  # noqa: BLE001
                    models_info[kind] = {"available": False, "file": rel, "error": str(exc)}
            else:
                models_info[kind] = {
                    "available": True,
                    "file": rel,
                    "model": kind,
                    "height": 8,
                    "width": 8,
                    "flexible_size": kind == "cnn",
                    "num_states": info["num_states"],
                    "boundary": info["boundary"],
                }

        games_out[key] = {
            "key": key,
            "name": display_name,
            "config_file": cfg_file,
            "num_states": info["num_states"],
            "boundary": info["boundary"],
            "models": models_info,
        }

    return {
        "torch_available": st["available"],
        "torch_version": st["version"],
        "games": games_out,
    }


def nn_step_grid(model, cfg: dict, matrix: list[list[int]], include_cell_conf: bool = True):
    """
    Execută un singur pas de inferență NN pe `matrix` (H x W).

    Returnează (next_cells, cell_conf_or_None, min_conf_pct, mean_conf_pct).
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    h = len(matrix)
    w = len(matrix[0]) if h else 0
    kind = cfg["model"]
    num_states = int(cfg.get("num_states", 3))

    if kind == "mlp":
        th, tw = int(cfg["height"]), int(cfg["width"])
        if h != th or w != tw:
            raise ValueError(
                f"Rețeaua MLP a fost antrenată pe hărți {tw}×{th}, dar harta curentă este {w}×{h}. "
                f"Apasă „Adaptează la {tw}×{th}” sau alege modelul CNN (care funcționează pe orice dimensiune)."
            )

    with torch.no_grad():
        if kind == "cnn":
            x_2d = torch.tensor([matrix], dtype=torch.long)  # (1, H, W)
            x_oh = F.one_hot(x_2d, num_states).permute(0, 3, 1, 2).float()  # (1, S, H, W)
            logits = model(x_oh)
        else:
            x = torch.tensor([sum(matrix, [])], dtype=torch.long)  # (1, H*W)
            logits = model(x)
        probs = logits.softmax(dim=1)[0]  # (S, H, W)
        max_vals, pred = probs.max(dim=0)  # (H, W)

    next_cells = pred.tolist()
    min_conf = round(float(max_vals.min().item()) * 100.0, 2)
    mean_conf = round(float(max_vals.mean().item()) * 100.0, 2)
    cell_conf = (
        [[round(v * 100.0, 1) for v in row] for row in max_vals.tolist()]
        if include_cell_conf
        else None
    )
    return next_cells, cell_conf, min_conf, mean_conf


def run_nn_rollout(
    game_key: str,
    model_kind: str,
    init_cells: list[list[int]],
    num_generations: int,
    engine=None,
) -> dict[str, Any]:
    """
    Rulează rețeaua neuronală autoregresiv pentru până la `num_generations` pași.
    Dacă `engine` (SimulationEngine deja inițializat pe `init_cells`) este dat,
    rulează și algoritmul real pas cu pas pentru comparație exactă.
    """
    model, cfg, meta = load_nn_model(game_key, model_kind)
    h = len(init_cells)
    w = len(init_cells[0]) if h else 0
    total_cells = h * w

    # Nu trimitem matricea de încredere per-celulă la rulări enorme pentru a păstra JSON-ul rapid
    include_cell_conf = (total_cells * max(num_generations, 1)) <= 200_000

    nn_cur = [row[:] for row in init_cells]
    nn_states = [{"gen": 0, "cells": nn_cur}]
    alg_states = [{"gen": 0, "cells": [row[:] for row in init_cells]}] if engine is not None else None
    cell_confs: list[list[list[float]] | None] = [None]
    per_step = [{
        "gen": 0,
        "min_conf": 100.0,
        "mean_conf": 100.0,
        "diff_cells": 0 if engine is not None else None,
        "cell_acc": 100.0 if engine is not None else None,
    }]

    nn_ms = 0.0
    alg_ms = 0.0
    identical_steps = 0
    first_diff_gen: int | None = None
    overall_min_conf = 100.0
    mean_conf_sum = 0.0
    nn_reached_stable = False

    for step in range(1, num_generations + 1):
        t0 = time.perf_counter()
        nn_next, c_conf, min_c, mean_c = nn_step_grid(model, cfg, nn_cur, include_cell_conf=include_cell_conf)
        nn_ms += (time.perf_counter() - t0) * 1000.0

        nn_stable = nn_next == nn_cur
        nn_cur = nn_next
        nn_states.append({"gen": step, "cells": nn_cur})
        cell_confs.append(c_conf)

        overall_min_conf = min(overall_min_conf, min_c)
        mean_conf_sum += mean_c

        diff = None
        cell_acc = None
        alg_stable = False
        if engine is not None:
            ta = time.perf_counter()
            alg_next = engine.step().cells
            alg_ms += (time.perf_counter() - ta) * 1000.0
            alg_stable = engine.is_stable
            alg_states.append({"gen": step, "cells": [row[:] for row in alg_next]})

            diff = sum(a != b for ra, rb in zip(nn_cur, alg_next) for a, b in zip(ra, rb))
            cell_acc = round(100.0 * (total_cells - diff) / total_cells, 2) if total_cells else 100.0
            if diff == 0:
                identical_steps += 1
            elif first_diff_gen is None:
                first_diff_gen = step

        per_step.append({
            "gen": step,
            "min_conf": min_c,
            "mean_conf": mean_c,
            "diff_cells": diff,
            "cell_acc": cell_acc,
        })

        if engine is not None:
            # În modul comparație ne oprim devreme doar dacă AMBELE s-au stabilizat identic
            if nn_stable and alg_stable and diff == 0:
                nn_reached_stable = True
                break
        elif nn_stable:
            nn_reached_stable = True
            break

    steps_done = len(nn_states) - 1
    avg_mean_conf = round(mean_conf_sum / steps_done, 2) if steps_done > 0 else 100.0

    return {
        "nn_states": nn_states,
        "alg_states": alg_states,
        "cell_confs": cell_confs,
        "per_step": per_step,
        "nn_reached_stable": nn_reached_stable,
        "elapsed_ms": round(nn_ms, 1),
        "alg_elapsed_ms": round(alg_ms, 1) if engine is not None else None,
        "summary": {
            "game": game_key,
            "model": model_kind,
            "trained_size": [meta["width"], meta["height"]],
            "flexible_size": meta["flexible_size"],
            "trained_boundary": meta["boundary"],
            "epoch": meta["epoch"],
            "test_grid_acc": meta["test_grid_acc"],
            "test_cell_acc": meta["test_cell_acc"],
            "params_count": meta["params_count"],
            "compare": engine is not None,
            "total_steps": steps_done,
            "identical_steps": identical_steps if engine is not None else None,
            "first_diff_gen": first_diff_gen,
            "min_conf": round(overall_min_conf, 2),
            "mean_conf": avg_mean_conf,
        },
    }
