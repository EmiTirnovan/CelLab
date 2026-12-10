from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_NPZ_PATH = BASE_DIR / "dataset" / "langtons_ant_8x8_dataset.npz"

WIDTH, HEIGHT = 8, 8

SYMBOLS = {
    0: ".",  # White / Empty
    1: "#",  # Black / Filled
}


def format_grid(flat_state: np.ndarray, width: int = WIDTH, height: int = HEIGHT) -> str:
    grid = flat_state.reshape(height, width)
    rows = ["".join(SYMBOLS.get(int(val), str(val)) for val in row) for row in grid]
    return "\n".join(rows)


def load_and_prepare_data(
    npz_path: Path = DEFAULT_NPZ_PATH,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    data = np.load(npz_path)
    X = data["X"]  # starea la pasul T: shape (N, 64) pentru 8x8
    y = data["y"]  # starea la pasul T+1: shape (N, 64) pentru 8x8

    if len(X) != len(y):
        raise ValueError(f"Număr diferit de exemple între X ({len(X)}) și y ({len(y)}).")

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(X))
    test_size = int(len(X) * test_ratio)
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Randomizăm doar setul de training ca exemplele să nu fie consecutive
    train_shuffle = rng.permutation(len(X_train))
    X_train = X_train[train_shuffle]
    y_train = y_train[train_shuffle]

    return X_train, y_train, X_test, y_test


def print_samples(
    X: np.ndarray,
    y: np.ndarray,
    width: int = WIDTH,
    height: int = HEIGHT,
    count: int = 3,
) -> None:
    print(f"\n=== Afișare {min(count, len(X))} exemple Langton's Ant {width}x{height} (Starea T -> Starea T+1) ===")
    for i in range(min(count, len(X))):
        print(f"\n--- Exemplul #{i} ---")
        print("Input (Starea T):")
        print(format_grid(X[i], width, height))
        print("Output așteptat (Starea T+1):")
        print(format_grid(y[i], width, height))


def train_baseline_mlp(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> None:
    try:
        from sklearn.neural_network import MLPClassifier
    except ImportError:
        print("\n[Info] `scikit-learn` nu este instalat. Poți adăuga aici modelul tău (ex. PyTorch).")
        return

    model = MLPClassifier(
        hidden_layer_sizes=(128, 128),
        activation="relu",
        max_iter=15,
        random_state=42,
        verbose=True,
    )
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"\nAcuratețe pe setul de test: {acc:.4f}")


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_and_prepare_data(
        npz_path=DEFAULT_NPZ_PATH,
        test_ratio=0.2,
        seed=42,
    )

    print(f"Total exemple train : {len(X_train)} | X_train shape: {X_train.shape}")
    print(f"Total exemple test  : {len(X_test)}  | X_test shape : {X_test.shape}")

    print_samples(X_train, y_train, width=WIDTH, height=HEIGHT, count=3)
