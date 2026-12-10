"""
Rulează rețelele (MLP și CNN) pe O matrice inițială scrisă de tine și le compară
cu algoritmul real al jocului.

Fișierul cu exemplul: prima linie spune jocul, apoi matricea cu simbolurile jocului.

    game: forest_fire
    TTTTTTTT
    TTTFTTTT
    ...                (8 rânduri de 8 caractere pentru forest fire: . T F)

  * Numele jocului = numele fișierului din configs/ (forest_fire, game_of_life, ...)
    sau numele lui ("Forest Fire", "Langton's Ant"); majusculele/spațiile nu contează.
  * Liniile goale și comentariile ("# text" cu spațiu după #, sau "// text") sunt ignorate.
    Un rând ca "#....#.." e rând de grilă (# = celulă neagră în Langton's Ant).
  * Simbolurile fiecărui joc sunt cele din configs/<joc>.json.

    python nn_forest_fire/predict_one.py                          # exemplul inclus
    python nn_forest_fire/predict_one.py my_grid.txt              # MLP + CNN, 1 pas
    python nn_forest_fire/predict_one.py my_grid.txt --steps 3    # 3 pași la rând
    python nn_forest_fire/predict_one.py my_grid.txt --steps 500  # 500 pași (max 1000): ultimul + rezumat
    python nn_forest_fire/predict_one.py my_grid.txt --steps 50 --all   # fiecare din cei 50 de pași
    python nn_forest_fire/predict_one.py my_grid.txt --model cnn  # doar o rețea

  Pe mai mulți pași, fiecare rețea primește DOAR propriile predicții (nu se uită la
  algoritm); coloana "algoritm" e calculată separat, cu regula reală, pentru comparație.

Din cod / notebook:
    from predict_one import load_model, nn_step
    model, cfg = load_model("nn_forest_fire/CNN_NN_forest_fire_save.pt")
    next_grid, probs = nn_step(model, cfg, [[0,1,1,...], ...])   # matrice 8x8 de 0/1/2
"""

import argparse
import json
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from games import GAMES  # noqa: E402
from model import build_model  # noqa: E402
from cellab.core.models import ExperimentParams  # noqa: E402
from cellab.engine.simulation_engine import SimulationEngine  # noqa: E402
from cellab.presets.config_loader import list_config_files, load_preset_from_file  # noqa: E402

CONFIGS_DIR = os.path.join(ROOT, "configs")

MAX_STEPS = 1000        # câți pași în viitor se pot cere
SHOW_ALL_UP_TO = 10     # până la atâția pași se afișează fiecare pas; peste, doar ultimul

# Rețelele antrenate, per joc: vin din games.py (acolo se adaugă jocuri noi).
NETWORKS = {game: {"mlp": g["mlp"], "cnn": g["cnn"]} for game, g in GAMES.items()}

EXAMPLE = [
    "game: forest_fire",
    "TTTTT..T",
    "TTTT.TTT",
    "TT.TTTTT",
    "T..TFTT.",
    "TTTTTT.T",
    ".TT.TTTT",
    "TTTTT.TF",
    "T.TTTTTT",
]


# ---------------------------------------------------------------------------
# Rețele
# ---------------------------------------------------------------------------

def load_model(path: str, device: str = "cpu"):
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["config"]


@torch.no_grad()
def nn_step(model, cfg, matrix: list[list[int]]):
    """Un pas prezis de rețea. Returnează (matricea următoare, probabilitățile (stări, H, W))."""
    h, w = cfg["height"], cfg["width"]
    if len(matrix) != h or any(len(r) != w for r in matrix):
        raise ValueError(f"Rețeaua a fost antrenată pe hărți {h}x{w}; matricea ta e "
                         f"{len(matrix)}x{len(matrix[0]) if matrix else 0}.")
    x = torch.tensor([sum(matrix, [])])                 # (1, H*W)
    probs = model(x).softmax(dim=1)[0]                  # softmax pe stări, pentru fiecare celulă
    return probs.argmax(dim=0).tolist(), probs


# ---------------------------------------------------------------------------
# Jocuri (din configs/)
# ---------------------------------------------------------------------------

def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("'", "")).strip("_")


def available_games() -> dict[str, str]:
    """nume normalizat -> fișier config. Acceptă și numele fișierului, și numele jocului."""
    games = {}
    for path in list_config_files(CONFIGS_DIR):
        stem = os.path.splitext(os.path.basename(path))[0]
        games[_norm(stem)] = path
        with open(path, encoding="utf-8") as f:
            games.setdefault(_norm(json.load(f)["automaton"]["name"]), path)
    return games


def game_key(config_path: str) -> str:
    return os.path.splitext(os.path.basename(config_path))[0]


def read_example(lines: list[str], game_override: str | None = None):
    """Separă linia 'game:' de matrice. Returnează (cheia jocului, calea config, rândurile matricei)."""
    game, rows = None, []
    for line in lines:
        s = line.strip()
        # Comentariu = "# text" (diez + spațiu), "#" singur sau "// text". Un rând de grilă nu are
        # spații, deci "#....#.." (celule negre în Langton's Ant) NU e comentariu.
        if not s or s == "#" or s.startswith("# ") or s.startswith("//"):
            continue
        m = re.match(r"^(game|joc)\s*[:=]\s*(.+)$", s, re.IGNORECASE)
        if m:
            game = m.group(2).strip()
        else:
            rows.append(s)
    game = game_override or game
    if not game:
        raise SystemExit("Fișierul nu spune ce joc este. Adaugă o linie, de ex.:  game: forest_fire")
    games = available_games()
    path = games.get(_norm(game))
    if path is None:
        names = sorted({game_key(p) for p in games.values()})
        raise SystemExit(f"Jocul '{game}' nu există. Jocuri disponibile: {', '.join(names)}")
    if not rows:
        raise SystemExit("Fișierul nu conține nicio matrice.")
    return game_key(path), path, rows


def parse_rows(rows: list[str], defn) -> list[list[int]]:
    by_symbol = {ct.symbol: ct.state_id for ct in defn.cell_types}
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise SystemExit("Toate rândurile matricei trebuie să aibă aceeași lungime.")
    matrix = []
    for i, row in enumerate(rows):
        bad = [ch for ch in row if ch not in by_symbol]
        if bad:
            raise SystemExit(f"Rândul {i + 1}: simbolul '{bad[0]}' nu există în {defn.name}. "
                             f"Simboluri valide: {' '.join(by_symbol)}")
        matrix.append([by_symbol[ch] for ch in row])
    return matrix


def make_algorithm(config_path: str, matrix: list[list[int]], steps: int):
    """Motorul real (aceeași regulă ca în configs/), pornit din matricea dată."""
    defn, params, rule, _ = load_preset_from_file(config_path)
    run_params = ExperimentParams(
        automaton_name=defn.name, width=len(matrix[0]), height=len(matrix),
        num_generations=max(steps, 1), boundary_type=params.boundary_type,
        random_seed=params.random_seed,
    )
    engine = SimulationEngine(definition=defn, params=run_params, rule=rule)
    engine.initialize_world(custom_cells=[row[:] for row in matrix])
    return defn, engine


# ---------------------------------------------------------------------------
# Rulare
# ---------------------------------------------------------------------------

def main(argv=None, default_model: str = "both") -> None:
    ap = argparse.ArgumentParser(description="Rulează MLP și CNN pe un exemplu și compară cu algoritmul.")
    ap.add_argument("file", nargs="?", help="fișierul cu exemplul (linia 'game:' + matricea)")
    ap.add_argument("--grid", help="(la fel ca 'file', păstrat pentru compatibilitate)")
    ap.add_argument("--steps", type=int, default=1, help=f"câți pași în viitor (1..{MAX_STEPS})")
    ap.add_argument("--all", action="store_true", help="afișează fiecare pas, nu doar ultimul")
    ap.add_argument("--model", choices=["both", "mlp", "cnn"], default=default_model)
    ap.add_argument("--game", help="suprascrie linia 'game:' din fișier")
    args = ap.parse_args(argv)
    if not 1 <= args.steps <= MAX_STEPS:
        raise SystemExit(f"Numărul de pași trebuie să fie între 1 și {MAX_STEPS} (ai dat {args.steps}).")

    path = args.file or args.grid
    # utf-8-sig: ignoră BOM-ul pe care Notepad / PowerShell îl pun uneori la începutul fișierului
    lines = open(path, encoding="utf-8-sig").read().splitlines() if path else EXAMPLE
    key, config_path, rows = read_example(lines, args.game)

    start = parse_rows(rows, load_preset_from_file(config_path)[0])
    defn, engine = make_algorithm(config_path, start, args.steps)
    to_sym = {ct.state_id: ct.symbol for ct in defn.cell_types}

    def show(matrix) -> list[str]:
        return ["".join(to_sym.get(v, "?") for v in row) for row in matrix]

    wanted = ["mlp", "cnn"] if args.model == "both" else [args.model]
    nets = {}
    for kind in wanted:
        ckpt = NETWORKS.get(key, {}).get(kind)
        if ckpt and os.path.exists(os.path.join(ROOT, ckpt)):
            nets[kind.upper()] = load_model(ckpt)

    for name, (_, cfg) in nets.items():
        if (len(start), len(start[0])) != (cfg["height"], cfg["width"]):
            raise SystemExit(f"Rețeaua {name} pentru {key} a fost antrenată pe hărți "
                             f"{cfg['height']}x{cfg['width']}, dar matricea ta e "
                             f"{len(start)}x{len(start[0])}. Verifică numărul de rânduri și coloane.")

    print(f"Joc: {defn.name}   ({os.path.relpath(config_path, ROOT)}, margini {engine.params.boundary_type})")
    if not nets:
        print(f"Nu există încă rețele antrenate pentru '{key}'. Afișez doar algoritmul.")
    print("Matrice inițială:")
    print("\n".join(show(start)))

    steps = args.steps
    show_all = args.all or steps <= SHOW_ALL_UP_TO
    if not show_all:
        print(f"\n{steps} pași: afișez doar ultimul pas (adaugă --all ca să vezi fiecare pas).")

    # Fiecare rețea pornește din matricea dată și apoi primește DOAR propriile predicții
    # (pasul k+1 = rețea(predicția de la pasul k)). Coloana "algoritm" e regula reală.
    states = {name: start for name in nets}
    first_diff = {name: None for name in nets}
    same_steps = {name: 0 for name in nets}
    min_conf = {name: 100.0 for name in nets}
    cols = list(nets) + ["algoritm"]
    w = max(len(start[0]), max(len(c) for c in cols))
    for step in range(1, steps + 1):
        real = engine.step().cells
        grids, notes = {}, []
        for name, (model, cfg) in nets.items():
            states[name], probs = nn_step(model, cfg, states[name])
            grids[name] = states[name]
            wrong = sum(a != b for ra, rb in zip(states[name], real) for a, b in zip(ra, rb))
            if wrong == 0:
                same_steps[name] += 1
            elif first_diff[name] is None:
                first_diff[name] = step
            status = "IDENTIC" if wrong == 0 else f"DIFERIT ({wrong} celule)"
            conf = 100 * probs.max(dim=0).values.min().item()
            min_conf[name] = min(min_conf[name], conf)
            notes.append(f"{name}: {status}, încredere minimă {conf:.2f}%")
        grids["algoritm"] = real

        if show_all or step == steps:
            pad = len(f"Pas {steps}:") + 2          # aliniază antetul cu grilele și la "Pas 1000"
            print("\n" + f"Pas {step}:".ljust(pad) + "   ".join(f"{c:<{w}}" for c in cols))
            shown = [show(grids[c]) for c in cols]
            for parts in zip(*shown):
                print(" " * pad + "   ".join(p.ljust(w) for p in parts).rstrip())
            for note in notes:
                print(" " * pad + note)

    if nets and steps > 1:
        print(f"\nRezumat după {steps} pași (rețelele au folosit doar propriile predicții):")
        for name in nets:
            if first_diff[name] is None:
                print(f"  {name}: identic cu algoritmul la toți cei {steps} pași "
                      f"(încredere minimă {min_conf[name]:.2f}%)")
            else:
                print(f"  {name}: prima diferență la pasul {first_diff[name]}; "
                      f"pași identici {same_steps[name]}/{steps}")


if __name__ == "__main__":
    main()
