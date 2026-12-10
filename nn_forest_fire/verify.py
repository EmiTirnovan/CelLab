"""
Verificare: încarcă NN_forest_fire_save.pt și compară predicția rețelei cu
algoritmul real (ForestFireRule + SimulationEngine) pe o singură rulare.

    python nn_forest_fire/verify.py                 # o grilă aleatoare, un pas
    python nn_forest_fire/verify.py --seed 7 --steps 10   # 10 pași la rând (rollout)
    python nn_forest_fire/verify.py --trials 1000         # statistică pe 1000 grile noi

La rollout, rețeaua primește la fiecare pas PROPRIA predicție anterioară,
deci o singură greșeală se propagă: e testul cel mai strict.
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from model import build_model, predict  # noqa: E402
from cellab.core.id_generator import IDGenerator  # noqa: E402
from cellab.core.models import AutomatonDefinition, ExperimentParams  # noqa: E402
from cellab.engine.simulation_engine import SimulationEngine  # noqa: E402
from cellab.rules.forest_fire import ForestFireRule  # noqa: E402
from cellab.world.initializer import WorldInitializer  # noqa: E402

SYMBOLS = {0: ".", 1: "T", 2: "F"}


def load_model(path: str, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def make_engine(width: int, height: int, steps: int, seed: int):
    IDGenerator.reset_all()
    defn = AutomatonDefinition(name="Forest Fire", dimension=2, neighborhood_type="MOORE")
    defn.add_cell_type("Empty", ".")
    defn.add_cell_type("Tree", "T")
    defn.add_cell_type("Fire", "F")
    params = ExperimentParams(automaton_name=defn.name, width=width, height=height,
                              num_generations=steps, boundary_type="FIXED",
                              init_mode="RANDOM", random_seed=seed)
    engine = SimulationEngine(definition=defn, params=params, rule=ForestFireRule())
    start = WorldInitializer.from_random(params, num_states=3)
    engine.initialize_world(custom_cells=start.cells)
    return engine


def to_text(flat, width: int) -> list[str]:
    return ["".join(SYMBOLS[int(v)] for v in flat[i:i + width]) for i in range(0, len(flat), width)]


def run_once(model, cfg, seed: int, steps: int, show: bool = True) -> bool:
    w, h = cfg["width"], cfg["height"]
    engine = make_engine(w, h, steps, seed)
    nn_state = torch.tensor([sum(engine.current_grid.cells, [])])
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
            print(f"{'algoritm':<{w}}   {'retea':<{w}}")
            for a, b in zip(to_text(real, w), to_text(pred, w)):
                print(f"{a}   {b}")
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "NN_forest_fire_save.pt"))
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--trials", type=int, default=1)
    args = ap.parse_args()

    model, ckpt = load_model(args.ckpt)
    cfg = ckpt["config"]
    print(f"model: {cfg['model']}  epoca: {ckpt['epoch']}  metrici: {ckpt['metrics']}")

    if args.trials == 1:
        ok = run_once(model, cfg, args.seed, args.steps, show=True)
        print("\nREZULTAT:", "rețeaua = algoritmul" if ok else "rețeaua diferă de algoritm")
    else:
        passed = sum(run_once(model, cfg, args.seed + i, args.steps, show=False) for i in range(args.trials))
        print(f"{passed}/{args.trials} rulări identice cu algoritmul ({args.steps} pași fiecare)")
