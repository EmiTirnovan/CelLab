"""
Demo Livrabil 2 — toate automatele, rulate cu ACEEAȘI regulă generală (GeneralRule).

Utilizare:
    python3 main_l2_demo.py                      # toate automatele din configs/
    python3 main_l2_demo.py configs/sandpile.json # doar unul
    python3 main_l2_demo.py --gens 3              # limitează numărul de generații afișate
"""

import sys

from cellab.core.id_generator import IDGenerator
from cellab.engine.simulation_engine import SimulationEngine
from cellab.presets.config_loader import list_config_files, load_preset_from_file


def render(state, defn) -> str:
    if defn.value_mode == "numeric":
        return state.render_values()
    return state.render_ascii(defn.cell_types)


def run_demo(config_path: str, max_generations: int | None = None) -> None:
    IDGenerator.reset_all()
    defn, params, rule, init_cells = load_preset_from_file(config_path)
    if max_generations is not None:
        params.num_generations = min(params.num_generations, max_generations)

    print(f"=== {defn.name}  [{config_path}] ===")
    print(f"    {rule!r}")
    engine = SimulationEngine(definition=defn, params=params, rule=rule)
    engine.initialize_world(custom_cells=init_cells)

    for s in engine.run_simulation():
        rendered = render(s, defn)
        if params.height == 1:
            print(f"Gen {s.generation_index:>3}: {rendered}")
        else:
            print(f"--- Gen {s.generation_index} ---")
            print(rendered)

    if engine.is_stable:
        print(f"[Stabil la generația {engine.current_grid.generation_index - 1}]")
    print(f"[OK] {defn.name} finalizat.\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    gens = None
    if "--gens" in args:
        i = args.index("--gens")
        gens = int(args[i + 1])
        del args[i:i + 2]

    for path in args or list_config_files("configs"):
        run_demo(path, gens)
