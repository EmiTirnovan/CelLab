"""
Încărcarea unui automat dintr-un fișier JSON.

Formatul nou (regula generală):
{
  "automaton": {
    "name": "Forest Fire",
    "dimension": 2,
    "neighborhood_type": "MOORE",
    "value_mode": "discrete",               (opțional: "numeric" pt. Sandpile/Difuzie)
    "cell_types": [{"name": "Empty", "symbol": "."}, ...],
    "rule": { ...specificație GeneralRule... }
  },
  "params": {...},
  "init_cells": [[...], ...]               (matrice de id-uri)
    SAU
  "init_ascii": ["TTTT.", "TT.TT", ...]    (aceeași matrice scrisă cu simbolurile tipurilor)
}

Formatul vechi ("rule": "Rule30" / "BriansBrainRule" / "ForestFireRule") rămâne suportat.
"""

import glob
import json
import os

from cellab.core.models import AutomatonDefinition, ExperimentParams
from cellab.rules.brians_brain import BriansBrainRule
from cellab.rules.forest_fire import ForestFireRule
from cellab.rules.general_rule import GeneralRule
from cellab.rules.rule30 import Rule30
from cellab.rules.transition_rule import TransitionRule

_RULE_MAP: dict[str, type[TransitionRule]] = {
    "Rule30": Rule30,
    "BriansBrainRule": BriansBrainRule,
    "ForestFireRule": ForestFireRule,
}

CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs")


def build_rule(rule_spec, name: str) -> TransitionRule:
    """Construiește regula: dict -> GeneralRule, text -> una din clasele predefinite."""
    if isinstance(rule_spec, dict):
        return GeneralRule(rule_spec, name=name)
    rule_cls = _RULE_MAP.get(rule_spec)
    if rule_cls is None:
        raise ValueError(
            f"Regula '{rule_spec}' nu este recunoscută. Folosiți o specificație de regulă "
            f"generală (obiect JSON) sau una din: {list(_RULE_MAP)}"
        )
    return rule_cls()


def parse_ascii_grid(lines: list[str], defn: AutomatonDefinition) -> list[list[int]]:
    """Transformă o hartă scrisă cu simboluri (ex. 'TT.F') în matrice de id-uri."""
    by_symbol = {ct.symbol: ct.state_id for ct in defn.cell_types}
    matrix = []
    for r, line in enumerate(lines):
        row = []
        for c, ch in enumerate(line):
            if ch not in by_symbol:
                raise ValueError(
                    f"init_ascii: simbolul '{ch}' (rând {r}, coloană {c}) nu corespunde niciunui "
                    f"tip de celulă. Simboluri valide: {list(by_symbol)}"
                )
            row.append(by_symbol[ch])
        matrix.append(row)
    return matrix


def load_preset_from_dict(data: dict) -> tuple:
    auto = data["automaton"]
    p = data["params"]

    defn = AutomatonDefinition(
        name=auto["name"],
        dimension=auto["dimension"],
        neighborhood_type=auto["neighborhood_type"],
        value_mode=auto.get("value_mode", "discrete"),
    )
    for ct in auto.get("cell_types", []):
        defn.add_cell_type(
            name=ct["name"],
            symbol=ct["symbol"],
            color_hex=ct.get("color_hex", "#FFFFFF"),
        )

    params = ExperimentParams(
        automaton_name=auto["name"],
        width=p["width"],
        height=p["height"],
        num_generations=p["num_generations"],
        store_intermediate=p.get("store_intermediate", True),
        boundary_type=p.get("boundary_type", "FIXED"),
        init_mode=p.get("init_mode", "CUSTOM"),
        random_seed=p.get("random_seed", 42),
    )

    rule = build_rule(auto["rule"], name=auto["name"])
    if isinstance(rule, GeneralRule):
        rule.validate(defn)

    if "init_ascii" in data:
        init_cells = parse_ascii_grid(data["init_ascii"], defn)
    else:
        init_cells = data.get("init_cells", None)

    return defn, params, rule, init_cells


def load_preset_from_file(filepath: str) -> tuple:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return load_preset_from_dict(data)


def list_config_files(directory: str = CONFIGS_DIR) -> list[str]:
    """Toate fișierele de configurație (câte unul per automat) din `configs/`."""
    return sorted(glob.glob(os.path.join(os.path.abspath(directory), "*.json")))
