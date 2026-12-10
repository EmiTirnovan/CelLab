import numpy as np

SYMBOLS = {
    0: ".",  # Empty
    1: "T",  # Tree
    2: "F",  # Fire
}


def format_grid(flat_state: np.ndarray, width: int, height: int) -> str:
    grid = flat_state.reshape(height, width)
    rows = ["".join(SYMBOLS.get(int(val), str(val)) for val in row) for row in grid]
    return "\n".join(rows)


def load_and_prepare_data(
    npz_path: str = "dataset/forest_fire_dataset.npz",
    test_ratio: float = 0.2,
    seed: int = 42,
):
    data = np.load(npz_path)
    X = data["X"]  # starea la pasul T: shape (N, width * height)
    y = data["y"]  # starea la pasul T+1: shape (N, width * height)

    if len(X) != len(y):
        raise ValueError(f"Număr diferit de exemple între X ({len(X)}) și y ({len(y)}).")

    rng = np.random.default_rng(seed)

    # Permutăm indicii o dată pentru a împărți curat în train și test
    indices = rng.permutation(len(X))
    test_size = int(len(X) * test_ratio)
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Randomizăm (shuffle) suplimentar setul de training ca exemplele să nu fie consecutive
    train_shuffle = rng.permutation(len(X_train))
    X_train = X_train[train_shuffle]
    y_train = y_train[train_shuffle]

    return X_train, y_train, X_test, y_test


def print_samples(X: np.ndarray, y: np.ndarray, width: int = 6, height: int = 6, count: int = 3) -> None:
    print(f"\n=== Afișare {min(count, len(X))} exemple (Starea T -> Starea T+1) ===")
    for i in range(min(count, len(X))):
        print(f"\n--- Exemplul #{i} ---")
        print("Input (Starea T):")
        print(format_grid(X[i], width, height))
        print("Output așteptat (Starea T+1):")
        print(format_grid(y[i], width, height))


if __name__ == "__main__":
    WIDTH, HEIGHT = 8, 8

    X_train, y_train, X_test, y_test = load_and_prepare_data(
        npz_path="dataset/forest_fire_dataset.npz",
        test_ratio=0.2,
        seed=42,
    )

    print(f"Total exemple train : {len(X_train)} | X_train shape: {X_train.shape}")
    print(f"Total exemple test  : {len(X_test)}  | X_test shape : {X_test.shape}")

    print_samples(X_train, y_train, width=WIDTH, height=HEIGHT, count=3)