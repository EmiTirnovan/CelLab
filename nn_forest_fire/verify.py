"""
Verificare: încarcă o rețea salvată și compară predicția ei cu algoritmul real
al jocului (regula din configs/<joc>.json + SimulationEngine) pe grile aleatoare.

    python nn_forest_fire/verify.py                                   # Forest Fire, MLP
    python nn_forest_fire/verify.py --game brians_brain --model cnn   # alt joc / altă rețea
    python nn_forest_fire/verify.py --game langtons_ant --steps 10    # 10 pași la rând (rollout)
    python nn_forest_fire/verify.py --game brians_brain --trials 1000 # statistică pe 1000 grile
    python nn_forest_fire/verify.py --ckpt nn_forest_fire/X.pt        # orice fișier salvat
    python nn_forest_fire/verify.py --game langtons_ant --trials 1000 --warmup 5
        # algoritmul face întâi 5 pași, apoi se testează (grile ca în datele de antrenare)

Grilele de start sunt aleatoare, ca la generarea datelor (stări uniform aleatoare),
cu marginile jocului (FIXED / WRAP). La rollout, rețeaua primește la fiecare pas
PROPRIA predicție anterioară, deci o singură greșeală se propagă: e testul cel mai strict.
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from games import GAMES, game_info, path  # noqa: E402
from model import build_model, predict  # noqa: E402
from cellab.core.id_generator import IDGenerator  # noqa: E402
from cellab.core.models import ExperimentParams  # noqa: E402
from cellab.engine.simulation_engine import SimulationEngine  # noqa: E402
from cellab.presets.config_loader import load_preset_from_file  # noqa: E402
from cellab.world.initializer import WorldInitializer  # noqa: E402


def load_model(ckpt_path: str, device="cpu"):
    ckpt = torch.load(path(ckpt_path), map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def make_engine(config_path: str, width: int, height: int, steps: int, seed: int):
    """Motorul real, pornit dintr-o grilă aleatoare (ca la generarea datelor)."""
    IDGenerator.reset_all()
    defn, base, rule, _ = load_preset_from_file(path(config_path))
    params = ExperimentParams(automaton_name=defn.name, width=width, height=height,
                              num_generations=steps, boundary_type=base.boundary_type,
                              init_mode="RANDOM", random_seed=seed)
    engine = SimulationEngine(definition=defn, params=params, rule=rule)
    start = WorldInitializer.from_random(params, num_states=len(defn.cell_types))
    engine.initialize_world(custom_cells=start.cells)
    return engine


def to_text(flat, width: int, symbols: dict) -> list[str]:
    return ["".join(symbols.get(int(v), "?") for v in flat[i:i + width]) for i in range(0, len(flat), width)]


def run_once(model, cfg, info, seed: int, steps: int, show: bool = True, warmup: int = 0) -> bool:
    w, h = cfg["width"], cfg["height"]
    engine = make_engine(info["config"], w, h, steps + warmup, seed)
    # warmup: algoritmul real face întâi câțiva pași, ca grila să arate ca în datele de antrenare
    # (o grilă complet aleatoare e cel mai rar caz: ex. ~50 de furnici la Langton's Ant)
    for _ in range(warmup):
        engine.step()
    nn_state = torch.tensor([sum(engine.current_grid.cells, [])])
    if show:
        print("start:")
        print("\n".join(to_text(nn_state[0].tolist(), w, info["symbols"])))
    all_ok = True
    for step in range(1, steps + 1):
        real = sum(engine.step().cells, [])
        nn_state = predict(model, nn_state)
        pred = nn_state[0].tolist()
        ok = pred == real
        all_ok &= ok
        if show:
            wrong = sum(a != b for a, b in zip(pred, real))
            print(f"\n--- pas {step}: {'IDENTIC' if ok else f'{wrong} celule diferite'} ---")
            print(f"{'algoritm':<{max(w, 8)}}   retea")
            for a, b in zip(to_text(real, w, info["symbols"]), to_text(pred, w, info["symbols"])):
                print(f"{a:<{max(w, 8)}}   {b}")
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="forest_fire", choices=list(GAMES))
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    ap.add_argument("--ckpt", help="fișier salvat (implicit: cel din games.py pentru --game/--model)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0,
                    help="pași ai algoritmului real înainte de test (grile ca în datele de antrenare)")
    args = ap.parse_args()

    model, ckpt = load_model(args.ckpt or GAMES[args.game][args.model])
    cfg = ckpt["config"]
    game = cfg.get("game", "forest_fire")   # salvările vechi de Forest Fire nu au "game"
    info = game_info(game)
    test = ckpt["metrics"].get("test", {})
    print(f"joc: {game}  model: {cfg['model']}  epoca: {ckpt['epoch']}  "
          f"test grile corecte: {100 * test.get('grid_acc', float('nan')):.3f}%")

    if args.trials == 1:
        ok = run_once(model, cfg, info, args.seed, args.steps, show=True, warmup=args.warmup)
        print("\nREZULTAT:", "rețeaua = algoritmul" if ok else "rețeaua diferă de algoritm")
    else:
        passed = sum(run_once(model, cfg, info, args.seed + i, args.steps, show=False, warmup=args.warmup)
                     for i in range(args.trials))
        extra = f", după {args.warmup} pași de warmup" if args.warmup else ""
        print(f"{passed}/{args.trials} rulări identice cu algoritmul ({args.steps} pași fiecare{extra})")
