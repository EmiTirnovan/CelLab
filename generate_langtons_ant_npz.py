import os
from pathlib import Path
import numpy as np

from cellab.core.id_generator import IDGenerator
from cellab.engine.simulation_engine import SimulationEngine
from cellab.presets.config_loader import load_preset_from_file
from cellab.world.initializer import WorldInitializer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "configs" / "langtons_ant.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "dataset" / "langtons_ant_8x8_dataset.npz"


def generate_langtons_ant_npz(
    target_samples: int = 300_000,
    width: int = 8,
    height: int = 8,
    max_steps_per_episode: int = 100,
    boundary_type: str = "WRAP",
    deduplicate: bool = True,
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> None:
    os.makedirs(output_path.parent, exist_ok=True)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    seen_pairs: set[bytes] = set()

    seed = 1
    max_episodes = 5_000_000

    while len(X_list) < target_samples and seed <= max_episodes:
        IDGenerator.reset_all()

        defn, params, rule, _ = load_preset_from_file(str(config_path))

        # Ajustăm dimensiunile și parametrii pentru fiecare episod 8x8
        params.width = width
        params.height = height
        params.num_generations = max_steps_per_episode
        params.store_intermediate = False
        params.boundary_type = boundary_type
        params.init_mode = "RANDOM"
        params.random_seed = seed

        num_states = len(defn.cell_types) if defn.cell_types else 2

        engine = SimulationEngine(definition=defn, params=params, rule=rule)
        init_grid = WorldInitializer.from_random(params, num_states=num_states)
        engine.initialize_world(custom_cells=init_grid.cells)

        for _ in range(max_steps_per_episode):
            current_grid = engine.current_grid
            next_grid = engine.step()

            # Evităm stările staționare (unde nu se mai schimbă nimic)
            if engine.is_stable or current_grid.equals(next_grid):
                break

            x_arr = np.array(current_grid.cells, dtype=np.uint8).flatten()
            y_arr = np.array(next_grid.cells, dtype=np.uint8).flatten()

            if deduplicate:
                pair_key = x_arr.tobytes() + y_arr.tobytes()
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

            X_list.append(x_arr)
            y_list.append(y_arr)

            if len(X_list) >= target_samples:
                break

        seed += 1
        if seed % 5000 == 0:
            print(f"Progres: {len(X_list)} / {target_samples} sample-uri (seed={seed})")

    X = np.stack(X_list, axis=0) if X_list else np.empty((0, width * height), dtype=np.uint8)
    y = np.stack(y_list, axis=0) if y_list else np.empty((0, width * height), dtype=np.uint8)

    np.savez_compressed(output_path, X=X, y=y)
    print(f"Gata! Salvat {len(X)} sample-uri în '{output_path}' | X={X.shape}, y={y.shape}")


if __name__ == "__main__":
    generate_langtons_ant_npz(
        target_samples=300_000,
        width=8,
        height=8,
        max_steps_per_episode=100,
        boundary_type="WRAP",
        deduplicate=True,
        config_path=DEFAULT_CONFIG_PATH,
        output_path=DEFAULT_OUTPUT_PATH,
    )