"""
Antrenarea rețelei care prezice pasul următor al unui automat celular.

Rulare (din rădăcina proiectului):
    python nn_forest_fire/train.py                                # Forest Fire, MLP
    python nn_forest_fire/train.py --model cnn                    # Forest Fire, CNN
    python nn_forest_fire/train.py --game brians_brain            # Brian's Brain, MLP
    python nn_forest_fire/train.py --game langtons_ant --model cnn

Jocurile disponibile și fișierele lor sunt în games.py. Pentru fiecare joc se iau
de acolo: setul de date, funcția care îl încarcă (load_and_prepare_data din
train_<joc>_nn.py, 80% train / 20% test), numărul de stări, marginile (FIXED/WRAP)
și fișierul în care se salvează rețeaua.

Într-un notebook:
    import sys; sys.path.insert(0, "nn_forest_fire")
    from train import train
    model, history = train({"game": "brians_brain", "model": "cnn"})

Din train se mai scoate un set de VALIDARE (val_ratio) folosit în timpul antrenării
pentru alegerea celui mai bun model. Setul de test e folosit o singură dată, la final.
Fișierul salvat conține greutățile, bias-urile, statisticile LayerNorm, configurația
(inclusiv jocul) și metricile: tot ce trebuie ca verify.py / predict_one.py
să reconstruiască rețeaua.
"""

import argparse
import importlib
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from games import game_info, path  # noqa: E402
from model import build_model  # noqa: E402

CONFIG = {
    "game": "forest_fire",   # vezi games.py
    "npz_path": None,        # implicit: din games.py
    "save_path": None,       # implicit: din games.py (separat pentru mlp / cnn)
    "model": "mlp",          # "mlp" (5 straturi dense) sau "cnn"
    "num_layers": 5,
    "hidden": 512,           # neuroni per strat ascuns (doar MLP)
    "cnn_channels": 64,      # canale per strat (doar CNN)
    "dropout": 0.0,          # regulile sunt deterministe: nu e nevoie de multă regularizare
    "epochs": 60,            # se poate opri mai devreme (early stopping, vezi "patience")
    "batch_size": 512,
    "lr": 2e-3,              # lr maxim pentru OneCycle
    "weight_decay": 1e-4,
    "label_smoothing": 0.0,
    "class_weights": None,   # ex. --class_weights 1,3,1 dacă o stare rară e prezisă prost
    "val_ratio": 0.1,
    "test_ratio": 0.2,
    "seed": 42,
    "patience": 6,           # early stopping după atâtea epoci fără îmbunătățire
    "grad_clip": 1.0,
    "print_every": 5,        # afișează o linie la fiecare N epoci (+ prima și ultima)
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_config(cfg: dict) -> dict:
    """Completează configurația cu datele jocului (stări, margini, fișiere)."""
    cfg = {**CONFIG, **(cfg or {})}
    info = game_info(cfg["game"])
    cfg["npz_path"] = path(cfg["npz_path"] or info["npz"])
    cfg["save_path"] = path(cfg["save_path"] or info[cfg["model"]])
    cfg["loader"] = info["loader"]
    cfg["num_states"] = info["num_states"]
    cfg["boundary"] = info["boundary"]
    cfg["symbols"] = info["symbols"]
    return cfg


def make_loaders(cfg: dict):
    loader = importlib.import_module(cfg["loader"])   # ex. train_brians_brain_nn
    X_train, y_train, X_test, y_test = loader.load_and_prepare_data(
        npz_path=cfg["npz_path"], test_ratio=cfg["test_ratio"], seed=cfg["seed"]
    )
    side = math.isqrt(X_train.shape[1])
    if side * side != X_train.shape[1]:
        raise ValueError(f"Hărțile din {cfg['npz_path']} nu sunt pătrate ({X_train.shape[1]} celule).")
    cfg["height"] = cfg["width"] = side
    top = int(max(X_train.max(), y_train.max()))
    if top >= cfg["num_states"]:
        raise ValueError(f"Datele conțin starea {top}, dar jocul are doar {cfg['num_states']} stări.")

    # Batch-ul de verificare (validare), scos din setul de train
    n_val = int(len(X_train) * cfg["val_ratio"])
    X_val, y_val = X_train[:n_val], y_train[:n_val]
    X_train, y_train = X_train[n_val:], y_train[n_val:]

    def ds(X, y):
        return TensorDataset(torch.from_numpy(X.astype(np.int64)), torch.from_numpy(y.astype(np.int64)))

    pin = torch.cuda.is_available()
    bs = cfg["batch_size"]
    train_dl = DataLoader(ds(X_train, y_train), batch_size=bs, shuffle=True, drop_last=True, pin_memory=pin)
    val_dl = DataLoader(ds(X_val, y_val), batch_size=bs * 4, pin_memory=pin)
    test_dl = DataLoader(ds(X_test, y_test), batch_size=bs * 4, pin_memory=pin)
    print(f"joc={cfg['game']}  stări={cfg['num_states']}  margini={cfg['boundary']}  hartă={side}x{side}")
    print(f"train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")
    return train_dl, val_dl, test_dl


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, cfg) -> dict:
    """Pierdere, acuratețe per celulă, per grilă (toate celulele corecte) și per stare."""
    model.eval()
    h, w, s = cfg["height"], cfg["width"], cfg["num_states"]
    total_loss = cells_ok = grids_ok = n = 0
    per_state_ok = torch.zeros(s)
    per_state_tot = torch.zeros(s)
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        target = yb.view(-1, h, w)
        logits = model(xb)
        total_loss += loss_fn(logits, target).item() * len(xb)
        ok = logits.argmax(dim=1) == target
        cells_ok += ok.sum().item()
        grids_ok += ok.flatten(1).all(dim=1).sum().item()
        per_state_tot += torch.bincount(target.flatten(), minlength=s).cpu().float()
        per_state_ok += torch.bincount(target[ok], minlength=s).cpu().float()
        n += len(xb)
    return {
        "loss": total_loss / n,
        "cell_acc": cells_ok / (n * h * w),
        "grid_acc": grids_ok / n,
        "acc_per_state": (per_state_ok / per_state_tot.clamp(min=1)).tolist(),
        "count_per_state": per_state_tot.long().tolist(),
    }


def save_checkpoint(path_, model, cfg, epoch, metrics, optimizer=None) -> None:
    torch.save({
        "model_state": model.state_dict(),   # toate greutățile, bias-urile, LayerNorm
        "config": cfg,                       # ca să putem reconstrui exact arhitectura (și jocul)
        "epoch": epoch,
        "metrics": metrics,
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "torch_version": torch.__version__,
    }, path_)


def train(cfg: dict | None = None):
    cfg = resolve_config(cfg)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = get_device()
    print(f"device: {device}")

    train_dl, val_dl, test_dl = make_loaders(cfg)
    model = build_model(cfg).to(device)
    print(f"model: {cfg['model'].upper()}  parametri: {sum(p.numel() for p in model.parameters()):,}")

    weights = torch.tensor(cfg["class_weights"], device=device) if cfg["class_weights"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["label_smoothing"])

    # AdamW: weight decay doar pe greutăți, nu pe bias-uri / LayerNorm
    decay = [p for n, p in model.named_parameters() if p.dim() > 1]
    no_decay = [p for n, p in model.named_parameters() if p.dim() <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["lr"],
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"], epochs=cfg["epochs"], steps_per_epoch=len(train_dl)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    h, w = cfg["height"], cfg["width"]
    best_key, bad_epochs = None, 0
    history = []
    t_start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running = 0.0
        train_ok = torch.zeros((), device=device)
        train_cells = 0
        for xb, yb in train_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).view(-1, h, w)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(xb)
                loss = loss_fn(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.detach()
            train_ok += (logits.detach().argmax(dim=1) == yb).sum()
            train_cells += yb.numel()

        val = evaluate(model, val_dl, loss_fn, device, cfg)
        val["train_loss"] = (running / len(train_dl)).item()
        val["train_acc"] = train_ok.item() / train_cells
        val["epoch"] = epoch
        history.append(val)

        # Cel mai bun model = acuratețea pe grilă cea mai mare, apoi loss-ul cel mai mic
        key = (val["grid_acc"], -val["loss"])
        stop_reason = None
        if best_key is None or key > best_key:
            best_key, bad_epochs = key, 0
            save_checkpoint(cfg["save_path"], model, cfg, epoch, val, optimizer)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                stop_reason = "early stopping"
        if val["grid_acc"] == 1.0 and val["loss"] < 1e-4:
            stop_reason = "validare perfectă — oprire"

        last = stop_reason is not None or epoch == cfg["epochs"]
        if epoch % cfg["print_every"] == 0 or epoch == 1 or last:
            print(f"epoch:{epoch} train loss:{val['train_loss']:.5f} acc:{100 * val['train_acc']:.3f}% | "
                  f"val loss:{val['loss']:.5f} val acc:{100 * val['cell_acc']:.3f}%   "
                  f"[{time.time() - t_start:.1f}s]")
        if stop_reason:
            print(stop_reason)
            break

    train_time = time.time() - t_start
    print(f"timp de antrenare: {train_time:.1f}s ({len(history)} epoci, "
          f"{train_time / len(history):.2f}s/epocă)")

    # Evaluare finală pe test, cu cel mai bun model salvat
    ckpt = torch.load(cfg["save_path"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test = evaluate(model, test_dl, loss_fn, device, cfg)
    print(f"cel mai bun model: epoca {ckpt['epoch']}")
    print(f"TEST | loss {test['loss']:.6f} | acc celule {100 * test['cell_acc']:.3f}% | "
          f"grile 100% corecte {100 * test['grid_acc']:.3f}%")
    parts = [f"'{cfg['symbols'][i]}' {100 * a:.3f}%" for i, a in enumerate(test["acc_per_state"])
             if test["count_per_state"][i] > 0]
    print("TEST pe stări | " + " | ".join(parts))
    save_checkpoint(cfg["save_path"], model, cfg, ckpt["epoch"],
                    {"val": ckpt["metrics"], "test": test, "train_time_s": train_time})
    print(f"salvat: {cfg['save_path']}")
    return model, history


def _parse_args() -> dict:
    ap = argparse.ArgumentParser(description="Antrenează MLP / CNN pentru un joc din games.py")
    for k, v in CONFIG.items():
        if k == "class_weights":
            ap.add_argument("--class_weights", type=lambda s: [float(x) for x in s.split(",")], default=None)
        elif k == "model":
            ap.add_argument("--model", choices=["mlp", "cnn"], default=v)
        elif v is None:
            ap.add_argument(f"--{k}", type=str, default=None)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    return vars(ap.parse_args())


if __name__ == "__main__":
    train(_parse_args())
