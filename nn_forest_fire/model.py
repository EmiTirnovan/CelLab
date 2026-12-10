"""
Modele PyTorch care prezic generația următoare din Forest Fire.

Intrare : grila la pasul T, shape (B, 64) cu valori 0/1/2 (Empty/Tree/Fire)
Ieșire  : logits shape (B, 3, 8, 8) -> softmax pe dimensiunea 1 = probabilitățile
          celor 3 stări pentru FIECARE celulă (câte 3 "neuroni finali" per celulă).

Două variante:
  * ForestFireMLP : 5 straturi complet conectate (varianta cerută).
  * ForestFireCNN : 5 straturi convoluționale. Regula e locală (vecinătate Moore 3x3),
                    deci un filtru 3x3 o poate învăța exact și funcționează pe orice
                    dimensiune de hartă. De obicei ajunge la 100% mai repede.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_STATES = 3  # 0 = Empty, 1 = Tree, 2 = Fire


def one_hot_grid(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(B, H*W) întregi -> (B, 3, H, W) float one-hot."""
    x = x.long().view(-1, height, width)
    return F.one_hot(x, NUM_STATES).permute(0, 3, 1, 2).float()


class ForestFireMLP(nn.Module):
    def __init__(self, height: int = 8, width: int = 8, hidden: int = 512,
                 num_layers: int = 5, dropout: float = 0.0):
        super().__init__()
        self.height, self.width = height, width
        cells = height * width
        in_dim, out_dim = cells * NUM_STATES, cells * NUM_STATES

        layers = []
        dim = in_dim
        for _ in range(num_layers - 1):  # num_layers-1 straturi ascunse + 1 strat de ieșire
            layers += [nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            dim = hidden
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = one_hot_grid(x, self.height, self.width).flatten(1)       # (B, 192)
        out = self.net(h)                                             # (B, 192)
        # (B, H, W, 3) -> (B, 3, H, W) ca să meargă direct în CrossEntropyLoss
        return out.view(b, self.height, self.width, NUM_STATES).permute(0, 3, 1, 2)


class ForestFireCNN(nn.Module):
    def __init__(self, height: int = 8, width: int = 8, channels: int = 64,
                 num_layers: int = 5, dropout: float = 0.0):
        super().__init__()
        self.height, self.width = height, width
        # Primul strat vede vecinătatea 3x3. Padding cu zero = margine FIXED
        # (în afara hărții nu e niciun foc), exact ca în simulator.
        layers = [nn.Conv2d(NUM_STATES, channels, 3, padding=1), nn.GELU()]
        for _ in range(num_layers - 2):
            layers += [nn.Conv2d(channels, channels, 1), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))
        layers.append(nn.Conv2d(channels, NUM_STATES, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = one_hot_grid(x, self.height, self.width)
        return self.net(x)                                            # (B, 3, H, W)


def build_model(config: dict) -> nn.Module:
    kind = config["model"]
    kw = dict(height=config["height"], width=config["width"],
              num_layers=config["num_layers"], dropout=config["dropout"])
    if kind == "mlp":
        return ForestFireMLP(hidden=config["hidden"], **kw)
    if kind == "cnn":
        return ForestFireCNN(channels=config.get("cnn_channels", 64), **kw)
    raise ValueError(f"Model necunoscut: {kind} (mlp | cnn)")


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """(B, H*W) -> (B, H*W) starea prezisă (argmax după softmax)."""
    model.eval()
    logits = model(x)
    return logits.softmax(dim=1).argmax(dim=1).flatten(1)
