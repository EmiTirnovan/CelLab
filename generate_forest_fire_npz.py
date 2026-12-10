import os
import numpy as np

from cellab.core.id_generator import IDGenerator
from cellab.core.models import AutomatonDefinition, ExperimentParams
from cellab.engine.simulation_engine import SimulationEngine
from cellab.rules.forest_fire import ForestFireRule
from cellab.world.initializer import WorldInitializer


def build_forest_fire_definition() -> AutomatonDefinition:
    """Creează definiția Forest Fire compatibilă cu GeneralRule / ForestFireRule."""
    defn = AutomatonDefinition(
        name="Forest Fire",
        dimension=2,
        neighborhood_type="MOORE",
        value_mode="discrete",
    )
    defn.add_cell_type(name="Empty", symbol=".", color_hex="#1a0a00")
    defn.add_cell_type(name="Tree", symbol="T", color_hex="#228b22")
    defn.add_cell_type(name="Fire", symbol="F", color_hex="#ff4500")
    return defn


def generate_forest_fire_npz(
    target_samples: int = 300_000,
    width: int = 6,
    height: int = 6,
    max_steps_per_episode: int = 40,
    boundary_type: str = "FIXED",
    deduplicate: bool = True,
    output_path: str = "dataset/forest_fire_dataset.npz",
) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    seen_pairs: set[bytes] = set()

    defn = build_forest_fire_definition()
    num_states = len(defn.cell_types)  # 3 stări: 0=Empty, 1=Tree, 2=Fire

    seed = 1
    max_episodes = 5_000_000

    while len(X_list) < target_samples and seed <= max_episodes:
        IDGenerator.reset_all()

        params = ExperimentParams(
            automaton_name=defn.name,
            width=width,
            height=height,
            num_generations=max_steps_per_episode,
            store_intermediate=False,
            boundary_type=boundary_type,
            init_mode="RANDOM",
            random_seed=seed,
        )

        # ForestFireRule moștenește GeneralRule
        rule = ForestFireRule()
        engine = SimulationEngine(definition=defn, params=params, rule=rule)

        init_grid = WorldInitializer.from_random(params, num_states=num_states)
        engine.initialize_world(custom_cells=init_grid.cells)

        for _ in range(max_steps_per_episode):
            current_grid = engine.current_grid
            next_grid = engine.step()

            # Evităm loop-urile / stările staționare (unde nu se mai schimbă nimic)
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
    generate_forest_fire_npz(
        target_samples=300_000,
        width=8,
        height=8,
        max_steps_per_episode=40,
        boundary_type="FIXED",
        deduplicate=True,
        output_path="dataset/forest_fire_dataset.npz",
    )